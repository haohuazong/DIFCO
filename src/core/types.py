"""Typed wake-model inputs and outputs shared by downstream domains."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class WindState:
    """One steady inflow state using the MATLAB meteorological convention."""

    speed_mps: float
    direction_from_deg: float
    turbulence_intensity: float
    probability: float = 1.0
    reference_power_mw: float | None = None

    @property
    def energy_reference(self) -> float:
        """Return isolated-turbine power used for relative AEP weighting.

        Legacy states fall back to the below-rated constant-``C_p`` scaling
        ``U**3``.  Speed-quadrature states can instead carry a tabulated
        electrical power, preventing above-rated wind speeds from being
        weighted as cubic power.
        """

        return (
            self.speed_mps**3
            if self.reference_power_mw is None
            else self.reference_power_mw
        )


@dataclass
class FarmResult:
    """Turbine diagnostics for one state.

    ``available_power_fraction`` is the kinetic cubic rotor-inflow ratio used
    by the wake solver. Electrical power is in ``turbine_power_mw``. An
    undefined electrical power ratio is represented by zero and a false
    ``power_fraction_defined`` mask, never used to accumulate absolute AEP.
    """

    power_fraction: Tensor
    available_power_fraction: Tensor
    effective_speed_mps: Tensor
    transverse_speed_mps: Tensor
    turbulence_intensity: Tensor
    wind_frame_positions_m: Tensor
    convection_speed_mps: Tensor | None = None
    pairwise_gate: Tensor | None = None
    fixed_point_residual: Tensor | None = None
    turbulence_fixed_point_residual: Tensor | None = None
    turbine_power_mw: Tensor | None = None
    power_equivalent_speed_mps: Tensor | None = None
    power_fraction_defined: Tensor | None = None

    @property
    def farm_power_fraction(self) -> Tensor:
        return self.power_fraction.mean()


@dataclass
class BladePointResult:
    """Yawed blade-point inflow sampled from the differentiable wake field."""

    mean_speed_mps: Tensor
    turbulence_intensity: Tensor
    radial_positions_m: Tensor
    azimuth_rad: Tensor
    rotor_effective_speed_mps: Tensor | None = None
    rotor_turbulence_intensity: Tensor | None = None


@dataclass
class WindRoseResult:
    """Steady-state evaluations and their occurrence/energy weights."""

    state_power_fraction: Tensor
    state_probabilities: Tensor
    state_results: list[FarmResult]
    state_energy_weights: Tensor | None = None
    state_power_mw: Tensor | None = None

    @property
    def state_energy_values(self) -> Tensor:
        """Values multiplied by energy weights: MW in curve mode, ratios in legacy mode."""
        return self.state_power_mw if self.state_power_mw is not None else self.state_power_fraction

    @property
    def aep_normalized(self) -> Tensor:
        weights = (
            self.state_energy_weights
            if self.state_energy_weights is not None
            else self.state_probabilities
        )
        return (self.state_energy_values * weights).sum()
