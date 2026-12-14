"""Per-turbine V80 stress-DEL surrogate with analytical wake features."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from difco.core.types import FarmResult, WindState
from .data import OperatingSchedule
from difco.wake.differentiable import DifferentiableFarmModel


OUTPUT_NAMES = (
    "combined_del_pa", "flapwise_del_pa", "edgewise_del_pa",
    "combined_damage", "flapwise_damage", "edgewise_damage",
)
DEL_OUTPUT_NAMES = OUTPUT_NAMES[:3]

PROBE_FEATURE_NAMES = ("ambient_speed_mps", "ambient_ti", "yaw_rad", "effective_speed_mps",
    "effective_ti", "transverse_speed_mps", "rpm", "pitch_rad", "upstream_weight",
    "weighted_crosswind_D", "weighted_downwind_D", "weighted_source_yaw_rad", "weighted_abs_crosswind_D",
    *tuple(f"rotor_speed_mps_{i}" for i in range(9)), *tuple(f"rotor_ti_{i}" for i in range(9)))

ROTOR23_OMITTED_FEATURE_NAMES = (
    "ambient_speed_mps", "ambient_ti", "transverse_speed_mps",
    "upstream_weight", "weighted_crosswind_D", "weighted_downwind_D",
    "weighted_source_yaw_rad", "weighted_abs_crosswind_D",
)
ROTOR23_FEATURE_NAMES = tuple(
    name for name in PROBE_FEATURE_NAMES if name not in ROTOR23_OMITTED_FEATURE_NAMES
)
ROTOR23_FEATURE_INDICES = tuple(PROBE_FEATURE_NAMES.index(name) for name in ROTOR23_FEATURE_NAMES)
if len(PROBE_FEATURE_NAMES) != 31 or len(ROTOR23_FEATURE_NAMES) != 23:
    raise RuntimeError("Unexpected raw DEL feature contract")


def rotor_probe_features(
    wake: DifferentiableFarmModel,
    solution: dict[str, Tensor | dict[str, Tensor]],
    rotor_diameter_m: float,
) -> Tensor:
    """Return nine local speeds and TIs per turbine, center then an eight-point ring.

    Ring points lie at 0.35 rotor diameters; azimuth starts at the upper
    vertical point and advances uniformly around the yawed rotor. Features
    retain the solved wake's layout and yaw derivatives.
    """
    yaw = solution["yaw_rad"]
    if not isinstance(yaw, Tensor):
        raise ValueError("Invalid solved wake state: yaw tensor missing.")
    radii = yaw.new_tensor([0.0, 0.35 * rotor_diameter_m])
    azimuth = torch.arange(8, dtype=yaw.dtype, device=yaw.device) * (math.pi / 4.0)
    fields = wake.blade_point_fields_from_solution(
        solution, radii, azimuth, allow_rotor_center=True
    )
    speed = torch.cat((fields.mean_speed_mps[:, :1, 0], fields.mean_speed_mps[:, :, 1]), dim=-1)
    ti = torch.cat((fields.turbulence_intensity[:, :1, 0], fields.turbulence_intensity[:, :, 1]), dim=-1)
    return torch.cat((speed, ti), dim=-1)


def flow_features(
    farm: FarmResult,
    yaw_rad: Tensor,
    state: WindState,
    schedule: OperatingSchedule,
    rotor_diameter_m: float,
    control_speed_mps: Tensor | None = None,
) -> Tensor:
    """Return [turbine, 13] features using the actual rotor control speed when supplied."""

    xy = farm.wind_frame_positions_m / rotor_diameter_m
    dx = xy[:, 0][None, :] - xy[:, 0][:, None]  # source, receiver
    dy = xy[:, 1][None, :] - xy[:, 1][:, None]
    n = yaw_rad.numel()
    eye = torch.eye(n, dtype=torch.bool, device=yaw_rad.device)
    weight = (torch.sigmoid(5.0 * dx) * torch.exp(-0.5 * dy.square())).masked_fill(eye, 0.0)
    total = weight.sum(dim=0)
    scale = total + 1.0e-8
    effective_speed = (farm.effective_speed_mps if control_speed_mps is None
                       else control_speed_mps)
    if effective_speed.shape != farm.effective_speed_mps.shape:
        raise ValueError('Rotor control speed must have one value per turbine')
    rpm, pitch = schedule.evaluate(effective_speed)
    constant = lambda value: yaw_rad.new_full((n,), float(value))
    return torch.stack((
        constant(state.speed_mps), constant(state.turbulence_intensity),
        yaw_rad, effective_speed, farm.turbulence_intensity,
        farm.transverse_speed_mps, rpm, pitch,
        total, (weight * dy).sum(dim=0) / scale,
        (weight * dx).sum(dim=0) / scale,
        (weight * yaw_rad[:, None]).sum(dim=0) / scale,
        (weight * dy.abs()).sum(dim=0) / scale,
    ), dim=-1)


class DelMLP(nn.Module):
    """Shared float64 MLP mapping flow features to standardized log labels."""

    def __init__(self, feature_count: int = 13, width: int = 96, output_count: int = 6) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_count, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, output_count),
        )
        self.double()

    def forward(self, features: Tensor) -> Tensor:
        return self.net(features)


@dataclass(frozen=True)
class DelScaler:
    """Training-only affine transforms for features and log-positive labels."""

    feature_mean: Tensor
    feature_std: Tensor
    target_mean: Tensor
    target_std: Tensor
    feature_min: Tensor
    feature_max: Tensor

    def predict(self, network: DelMLP, features: Tensor) -> Tensor:
        normalized = (features - self.feature_mean) / self.feature_std
        return torch.exp(network(normalized) * self.target_std + self.target_mean)
