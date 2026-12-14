"""Direction-speed wind-climate quadrature for AEP and fatigue studies."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares
from scipy.optimize import brentq
from scipy.special import gamma
from scipy.interpolate import PchipInterpolator
import yaml

from .types import WindState


@dataclass(frozen=True)
class WeibullSector:
    """One directional sector with a conditional Weibull speed model."""

    state_id: str
    direction_from_deg: float
    probability: float
    turbulence_intensity: float
    shape_k: float
    scale_a_mps: float


@dataclass(frozen=True)
class SpeedQuadrature:
    """Positive speed nodes and probability weights for one Weibull sector."""

    speed_mps: np.ndarray
    weights: np.ndarray
    method: str

    def moment(self, order: int) -> float:
        """Return the quadrature estimate of ``E[U**order]``."""

        if order < 0:
            raise ValueError("Moment order must be non-negative.")
        return float(np.dot(self.weights, self.speed_mps**order))


@dataclass(frozen=True)
class TabulatedPowerCurve:
    """CSV-linear or YAML-PCHIP power curve, zero outside operating support."""

    speed_mps: np.ndarray
    power_mw: np.ndarray
    source_path: Path
    interpolation: str = "linear"

    def __call__(self, speed_mps: float | np.ndarray) -> float | np.ndarray:
        values = np.asarray(speed_mps, dtype=np.float64)
        interpolated = np.interp(
            values,
            self.speed_mps,
            self.power_mw,
            left=0.0,
            right=0.0,
        )
        if self.interpolation == "pchip":
            clipped = np.clip(values, self.speed_mps[0], self.speed_mps[-1])
            interpolated = np.where((values >= self.speed_mps[0]) & (values <= self.speed_mps[-1]), PchipInterpolator(self.speed_mps, self.power_mw)(clipped), 0.0)
        if np.ndim(speed_mps) == 0:
            return float(interpolated)
        return interpolated

    def equivalent_speed(self, power_mw: float) -> float:
        """Lowest operating speed reproducing a requested power, including nonmonotone tables."""
        for left, right in zip(self.speed_mps[:-1], self.speed_mps[1:]):
            f_left = float(self(left)) - power_mw
            f_right = float(self(right)) - power_mw
            if f_left == 0:
                return float(left)
            if f_left * f_right <= 0:
                return float(brentq(lambda speed: float(self(speed)) - power_mw, left, right, xtol=1e-12))
        raise ValueError("Requested power is outside the operating power curve.")


def _positive_scalar(value: float, name: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return parsed


def weibull_raw_moment(shape_k: float, scale_a_mps: float, order: int) -> float:
    """Return the analytical raw Weibull speed moment."""

    shape = _positive_scalar(shape_k, "shape_k")
    scale = _positive_scalar(scale_a_mps, "scale_a_mps")
    if order < 0:
        raise ValueError("Moment order must be non-negative.")
    return float(scale**order * gamma(1.0 + order / shape))


def weibull_moment_quadrature(
    shape_k: float,
    scale_a_mps: float,
    order: int,
) -> SpeedQuadrature:
    """Return an ``order``-node Gaussian rule matching Weibull moments.

    The generalized eigenproblem is formed in the dimensionless variable
    ``U / A``.  An ``n``-node rule matches raw moments through degree
    ``2*n - 1`` up to floating-point conditioning.  Orders three and five are
    intended for the differentiable inner loop.
    """

    shape = _positive_scalar(shape_k, "shape_k")
    scale = _positive_scalar(scale_a_mps, "scale_a_mps")
    if order < 1 or order > 6:
        raise ValueError("Moment-matched Weibull quadrature supports orders 1 through 6.")
    moments = np.asarray(
        [gamma(1.0 + degree / shape) for degree in range(2 * order)],
        dtype=np.float64,
    )
    hankel = np.fromfunction(
        lambda row, column: moments[(row + column).astype(int)],
        (order, order),
        dtype=int,
    )
    shifted = np.fromfunction(
        lambda row, column: moments[(row + column + 1).astype(int)],
        (order, order),
        dtype=int,
    )
    cholesky = np.linalg.cholesky(hankel)
    left_solved = solve_triangular(
        cholesky, shifted, lower=True, check_finite=True
    )
    jacobi = solve_triangular(
        cholesky, left_solved.T, lower=True, check_finite=True
    ).T
    jacobi = 0.5 * (jacobi + jacobi.T)
    nodes_dimensionless, eigenvectors = np.linalg.eigh(jacobi)
    weights = np.square(eigenvectors[0])
    weights = weights / weights.sum()
    if np.any(nodes_dimensionless <= 0.0) or np.any(weights <= 0.0):
        raise RuntimeError("Weibull moment quadrature did not produce positive nodes and weights.")
    return SpeedQuadrature(
        speed_mps=scale * nodes_dimensionless,
        weights=weights,
        method=f"weibull_moment_gauss_{order}",
    )


def weibull_reference_quadrature(
    shape_k: float,
    scale_a_mps: float,
    order: int = 10,
) -> SpeedQuadrature:
    """Return a stable probability-space Gauss-Legendre reference rule."""

    shape = _positive_scalar(shape_k, "shape_k")
    scale = _positive_scalar(scale_a_mps, "scale_a_mps")
    if order < 2:
        raise ValueError("Reference Weibull quadrature order must be at least two.")
    abscissa, weights = np.polynomial.legendre.leggauss(order)
    probabilities = 0.5 * (abscissa + 1.0)
    speeds = scale * (-np.log1p(-probabilities)) ** (1.0 / shape)
    return SpeedQuadrature(
        speed_mps=speeds.astype(np.float64),
        weights=(0.5 * weights).astype(np.float64),
        method=f"weibull_probability_gauss_legendre_{order}",
    )


def weibull_power_moment_quadrature(
    shape_k: float,
    scale_a_mps: float,
    order: int,
    power_curve: Callable[[float | np.ndarray], float | np.ndarray],
    *,
    reference_order: int = 10,
) -> SpeedQuadrature:
    """Match Weibull moments and reference electrical power simultaneously.

    An ``n``-node rule matches probability, raw speed moments 1 through
    ``2*n-2``, and the isolated-turbine power expectation from the declared
    reference rule.  This makes the inner AEP quadrature auditable without
    using power-equivalent wind speed for fatigue.
    """

    if order < 2 or order > 6:
        raise ValueError("Power-moment quadrature supports orders 2 through 6.")
    initial = weibull_moment_quadrature(shape_k, scale_a_mps, order)
    reference = weibull_reference_quadrature(
        shape_k, scale_a_mps, reference_order
    )
    reference_power = float(
        np.dot(reference.weights, np.asarray(power_curve(reference.speed_mps)))
    )
    moments = np.asarray(
        [
            weibull_raw_moment(shape_k, scale_a_mps, degree)
            for degree in range(1, 2 * order - 1)
        ],
        dtype=np.float64,
    )

    def residual(candidate: np.ndarray) -> np.ndarray:
        speed = candidate[:order]
        weight = candidate[order:]
        power = np.asarray(power_curve(speed), dtype=np.float64)
        moment_error = np.asarray(
            [
                (np.dot(weight, speed**degree) - target) / target
                for degree, target in enumerate(moments, start=1)
            ]
        )
        power_scale = max(abs(reference_power), 1.0e-3)
        return np.concatenate(
            (
                np.asarray([weight.sum() - 1.0]),
                moment_error,
                np.asarray([(np.dot(weight, power) - reference_power) / power_scale]),
            )
        )

    candidate = np.concatenate((initial.speed_mps, initial.weights))
    upper_speed = max(50.0, 5.0 * float(scale_a_mps))
    solution = least_squares(
        residual,
        candidate,
        bounds=(
            np.concatenate((np.full(order, 1.0e-3), np.full(order, 1.0e-10))),
            np.concatenate((np.full(order, upper_speed), np.ones(order))),
        ),
        xtol=1.0e-13,
        ftol=1.0e-13,
        gtol=1.0e-13,
        max_nfev=5000,
    )
    maximum_residual = float(np.max(np.abs(residual(solution.x))))
    # Cut-in/cut-out and rated transitions can trap a single moment-rule start.
    # Try deterministic alternate starts without relaxing the scientific gate.
    if maximum_residual > 1.0e-2:
        generator = np.random.default_rng(20261029)
        for _ in range(12):
            alternate = candidate.copy()
            alternate[:order] = np.clip(initial.speed_mps * np.exp(generator.normal(0.0, .15, order)), .0011, upper_speed * .999)
            trial = least_squares(residual, alternate,
                bounds=(np.r_[np.full(order,.001),np.full(order,1e-10)], np.r_[np.full(order,upper_speed),np.ones(order)]),
                xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=5000)
            trial_residual = float(np.max(np.abs(residual(trial.x))))
            if trial_residual < maximum_residual:
                solution, maximum_residual = trial, trial_residual
            if maximum_residual <= 1e-2:
                break
    if maximum_residual > 1.0e-2:
        raise RuntimeError(
            "Power-moment Weibull quadrature failed: "
            f"status={solution.status}, max_residual={maximum_residual:.3e}."
        )
    sorting = np.argsort(solution.x[:order])
    return SpeedQuadrature(
        speed_mps=solution.x[:order][sorting],
        weights=solution.x[order:][sorting],
        method=f"weibull_power_moment_{order}_reference_{reference_order}",
    )


def load_tabulated_power_curve(path: Path) -> TabulatedPowerCurve:
    """Load an electrical curve from CSV or a turbine YAML operating table."""

    resolved = Path(path).expanduser().resolve()
    if resolved.suffix.lower() in {".yaml", ".yml"}:
        operating = yaml.safe_load(resolved.read_text(encoding="utf-8"))["operating"]
        speed = np.asarray(operating["wind_speed_m_s"], dtype=np.float64)
        power = np.asarray(operating["electrical_power_mw"], dtype=np.float64)
        if speed.shape != power.shape or not np.isfinite(speed).all() or not np.isfinite(power).all() or np.any(np.diff(speed) <= 0) or np.any(power < 0):
            raise ValueError(f"Invalid operating power curve in {resolved}")
        return TabulatedPowerCurve(speed, power, resolved, "pchip")
    with resolved.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or not {"speed_mps", "power_mw"}.issubset(rows[0]):
        raise ValueError(f"{resolved.name} must contain speed_mps and power_mw.")
    speed = np.asarray([float(row["speed_mps"]) for row in rows], dtype=np.float64)
    power = np.asarray([float(row["power_mw"]) for row in rows], dtype=np.float64)
    if (
        np.any(~np.isfinite(speed))
        or np.any(~np.isfinite(power))
        or np.any(np.diff(speed) <= 0.0)
        or np.any(power < 0.0)
    ):
        raise ValueError("Power-curve speeds must increase and values must be finite/non-negative.")
    return TabulatedPowerCurve(speed, power, resolved)


def load_weibull_sectors(path: Path) -> list[WeibullSector]:
    """Load the Weibull fields carried by the managed Horns Rev CSV files."""

    resolved = Path(path).expanduser().resolve()
    with resolved.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {
        "state_id",
        "direction_from_deg",
        "probability",
        "turbulence_intensity",
        "weibull_shape_k",
        "weibull_scale_A_mps",
    }
    if not rows or not required.issubset(rows[0]):
        missing = sorted(required - set(rows[0] if rows else ()))
        raise ValueError(f"{resolved.name} is missing Weibull fields: {', '.join(missing)}")
    sectors = [
        WeibullSector(
            state_id=str(row["state_id"]),
            direction_from_deg=float(row["direction_from_deg"]),
            probability=float(row["probability"]),
            turbulence_intensity=float(row["turbulence_intensity"]),
            shape_k=_positive_scalar(float(row["weibull_shape_k"]), "weibull_shape_k"),
            scale_a_mps=_positive_scalar(
                float(row["weibull_scale_A_mps"]), "weibull_scale_A_mps"
            ),
        )
        for row in rows
    ]
    if any(sector.probability < 0.0 for sector in sectors):
        raise ValueError("Directional probabilities must be non-negative.")
    probability_sum = sum(sector.probability for sector in sectors)
    if not math.isclose(probability_sum, 1.0, rel_tol=0.0, abs_tol=1.0e-6):
        raise ValueError("Directional Weibull-sector probabilities must sum to one.")
    return sectors


def expand_weibull_sectors(
    sectors: Sequence[WeibullSector],
    *,
    speed_order: int,
    power_curve: Callable[[float | np.ndarray], float | np.ndarray] | None = None,
    reference: bool = False,
    match_power: bool = False,
    power_reference_order: int = 10,
    operating_only: bool = False,
) -> tuple[list[str], list[WindState]]:
    """Expand directional sectors into joint direction-speed wind states."""

    state_ids: list[str] = []
    states: list[WindState] = []
    for sector in sectors:
        if reference:
            quadrature = weibull_reference_quadrature(
                sector.shape_k, sector.scale_a_mps, speed_order
            )
        elif match_power:
            if power_curve is None:
                raise ValueError("match_power=True requires a power_curve.")
            quadrature = weibull_power_moment_quadrature(
                sector.shape_k,
                sector.scale_a_mps,
                speed_order,
                power_curve,
                reference_order=power_reference_order,
            )
        else:
            quadrature = weibull_moment_quadrature(
                sector.shape_k, sector.scale_a_mps, speed_order
            )
        for speed_index, (speed, weight) in enumerate(
            zip(quadrature.speed_mps, quadrature.weights, strict=True)
        ):
            reference_power = (
                None if power_curve is None else float(power_curve(float(speed)))
            )
            if operating_only and reference_power is not None and reference_power <= 0.0:
                continue
            state_ids.append(f"{sector.state_id}_u{speed_index:02d}")
            states.append(
                WindState(
                    speed_mps=float(speed),
                    direction_from_deg=sector.direction_from_deg,
                    turbulence_intensity=sector.turbulence_intensity,
                    probability=sector.probability * float(weight),
                    reference_power_mw=reference_power,
                )
            )
    return state_ids, states


def select_inner_quadrature_order(
    three_point_error: float,
    five_point_error: float,
    *,
    tolerance: float,
) -> int:
    """Apply the paper protocol: use three nodes unless its audit fails."""

    if tolerance <= 0.0:
        raise ValueError("Quadrature tolerance must be positive.")
    if three_point_error <= tolerance:
        return 3
    if five_point_error <= tolerance:
        return 5
    raise RuntimeError(
        "Five-point Weibull quadrature fails the requested reference tolerance."
    )
