"""Directional LES calibration of empirical wake coefficients."""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping
import csv
import numpy as np
import torch
from torch import Tensor
from .core.config import NumericalParameters, PhysicalParameters
from .core.empirical_sets import empirical_coefficients
from .core.types import WindState
from .core.paths import DATA_ROOT
from .postpro.io import load_layout_csv
from .wake import DifferentiableFarmModel


@dataclass
class LesData:
    positions_m: Tensor
    states: tuple
    reference: np.ndarray


class LesEvaluator:
    """Exact dataset-mean loss and physical-coordinate gradients in float64.

    Each batch contributes its share of the mean squared error. The initial
    full-dataset loss supplies a fixed normalization throughout the fit.
    """

    def __init__(self, data: LesData, curve: Path, batch_size: int = 6):
        self.data, self.batch_size = data, batch_size
        self.defaults = empirical_coefficients("set_legacy")
        self.base = PhysicalParameters.from_set(
            "set_legacy", tip_speed_ratio=8.469, thrust_curve_yaml=str(curve)
        )
        self.numerical = NumericalParameters()
        self.m0 = None

    def block(
        self, values: Mapping[str, float | Tensor], start: int, stop: int
    ) -> Tensor:
        physical = replace(self.base, **values)
        model = DifferentiableFarmModel(
            physical, self.numerical, gradient_checkpoint_min_turbines=1000
        )
        yaw = torch.zeros(
            (stop - start, len(self.data.positions_m)),
            dtype=torch.float64,
            device=self.data.positions_m.device,
        )
        return model.evaluate_wind_rose(
            self.data.positions_m, yaw, self.data.states[start:stop]
        ).state_power_fraction

    def evaluate(
        self, values: Mapping[str, float], names: tuple[str, ...] = ()
    ) -> tuple:
        """Return metrics, dL/dphysical[names], and ordered efficiency [67]."""
        count = len(self.data.states)
        gradient = np.zeros(len(names), dtype=np.float64)
        predictions = []
        for start in range(0, count, self.batch_size):
            stop = min(start + self.batch_size, count)
            with torch.set_grad_enabled(bool(names)):
                vector = torch.tensor(
                    [values[n] for n in names],
                    dtype=torch.float64,
                    device=self.data.positions_m.device,
                    requires_grad=bool(names),
                )
                mapping = {**values, **dict(zip(names, vector))}
                prediction = self.block(mapping, start, stop)
                if names:
                    target = torch.as_tensor(
                        self.data.reference[start:stop],
                        dtype=torch.float64,
                        device=prediction.device,
                    )
                    loss = (
                        ((prediction - target) * 100).square().sum() / count / self.m0
                    )
                    gradient += (
                        torch.autograd.grad(loss, vector)[0].detach().cpu().numpy()
                    )
                predictions.append(prediction.detach().cpu().numpy())
        pred = np.concatenate(predictions)
        if not np.isfinite(pred).all() or not np.isfinite(gradient).all():
            raise ValueError("Nonfinite predictions/physical gradients")
        return metric_values(pred, self.data.reference, self.m0), gradient, pred


def metric_values(
    prediction: np.ndarray, reference: np.ndarray, m0: float | None
) -> dict:
    residual = 100 * (prediction - reference)
    mse = float(np.mean(residual**2))
    return {
        "normalized_loss": mse / m0 if m0 is not None else 1.0,
        "mse_percent2": mse,
        "rmse_percent": mse**0.5,
        "mae_percent": float(np.mean(np.abs(residual))),
        "max_absolute_error_percent": float(np.max(np.abs(residual))),
    }


def execute(config: dict, folder: Path) -> dict:
    """Rank sensitivities and fit the five most influential empirical coefficients."""
    from .shared import asset, save_rows, save_json

    _, positions = load_layout_csv(asset(config["layout"]))
    with asset(config["observations"]).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    data = LesData(
        positions.to(config["device"]),
        tuple(WindState(8.0, float(r["direction_from_deg"]), 0.077) for r in rows),
        np.array([float(r["efficiency"]) for r in rows]),
    )
    evaluator = LesEvaluator(data, asset(config["turbine"]), config["batch_size"])
    evaluator.numerical = NumericalParameters(
        smooth_convection_iterations=config["convection_iterations"]
    )
    defaults = evaluator.defaults
    candidates = tuple(
        n
        for n in defaults
        if n
        not in (
            "initial_wake_width_coefficient",
            "thrust_yaw_exponent",
            "power_yaw_exponent",
        )
    )
    evaluator.m0 = evaluator.evaluate(defaults)[0]["mse_percent2"]
    if evaluator.m0 <= 0:
        raise ValueError("Zero baseline MSE cannot define normalized sensitivities")
    gradient = evaluator.evaluate(defaults, candidates)[1]
    sensitivities = {n: float(g * defaults[n]) for n, g in zip(candidates, gradient)}
    names = sorted(candidates, key=lambda n: abs(sensitivities[n]), reverse=True)[:5]
    reference = torch.tensor([defaults[n] for n in names], dtype=torch.float64)
    raw = torch.nn.Parameter(torch.zeros_like(reference))
    optimizer = torch.optim.Adam([raw], lr=config["learning_rate"])
    history = []
    for index in range(config["updates"] + 1):
        sigmoid = raw.detach().sigmoid()
        values = {
            **defaults,
            **dict(zip(names, (reference * (0.5 + sigmoid)).tolist())),
        }
        metrics, gradient, _ = evaluator.evaluate(
            values, tuple(names) if index < config["updates"] else ()
        )
        history.append({"update": index, **metrics})
        if index < config["updates"]:
            raw.grad = torch.as_tensor(gradient) * reference * sigmoid * (1 - sigmoid)
            torch.nn.utils.clip_grad_norm_([raw], 10.0, error_if_nonfinite=True)
            optimizer.step()
    save_json(folder / "coefficients.json", values)
    save_json(folder / "sensitivities.json", sensitivities)
    save_rows(folder / "history.csv", history)
    return {"selected": names, "observations": len(rows), **metrics}
