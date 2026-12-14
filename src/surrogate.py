"""Frozen V80 damage-equivalent load network and its input scaling."""

from __future__ import annotations

import torch

from .loads.data import OperatingSchedule, V80AerodynamicData
from .loads.del_surrogate import (
    DelMLP,
    DelScaler,
    ROTOR23_FEATURE_INDICES,
    flow_features,
    rotor_probe_features,
)
from .core.paths import MODELS_ROOT

REGISTRY = MODELS_ROOT / "del"


class FrozenDelNetwork:
    """Evaluate the selected network using features from the coupled wake calculation."""

    def __init__(self, wake, device: str):
        saved = torch.load(
            REGISTRY / "model.pt", map_location=device, weights_only=True
        )
        self.network = DelMLP(23, 96, 3).to(device=device, dtype=torch.float64)
        self.network.load_state_dict(saved["network"])
        self.network.eval().requires_grad_(False)
        self.scaler = DelScaler(
            **{k: v.to(device=device) for k, v in saved["scaler"].items()}
        )
        self.schedule = OperatingSchedule(
            V80AerodynamicData.from_yaml(wake.physical.thrust_curve_yaml)
        )

    def evaluate(self, wake, xy, yaw, state):
        solution = wake.solve_wake_state(xy, yaw, state)
        farm = wake.farm_result_from_solution(solution)
        features = torch.cat(
            (
                flow_features(
                    farm,
                    yaw,
                    state,
                    self.schedule,
                    80.0,
                    solution["fields"]["rotor_control_speed_mps"],
                ),
                rotor_probe_features(wake, solution, 80.0),
            ),
            dim=1,
        )[:, ROTOR23_FEATURE_INDICES]
        values = self.scaler.predict(self.network, features)
        if (
            not bool(torch.isfinite(features).all())
            or not bool(torch.isfinite(values).all())
            or bool((values <= 0).any())
        ):
            raise FloatingPointError("Nonfinite transferred network inputs/DEL")
        outside = (features < self.scaler.feature_min) | (
            features > self.scaler.feature_max
        )
        return farm.turbine_power_mw, values, outside.sum()
