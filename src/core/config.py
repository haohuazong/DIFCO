"""Physical and numerical configuration shared by the model domains."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal
from types import MappingProxyType

from .empirical_sets import DEFAULT_PARAMETER_SET, ParameterSetName, empirical_coefficients
from .paths import V80_REFERENCE_TURBINE_PATH


_DEFAULT_EMPIRICAL = MappingProxyType(empirical_coefficients(DEFAULT_PARAMETER_SET))


@dataclass(frozen=True)
class PhysicalParameters:
    """Physical constants; omitted coefficients use the manuscript defaults."""

    rotor_diameter_m: float = 80.0
    baseline_thrust_coefficient: float = 0.80
    thrust_coefficient_mode: Literal["turbine_curve", "constant"] = "turbine_curve"
    thrust_curve_yaml: str = str(V80_REFERENCE_TURBINE_PATH)
    power_mode: Literal["turbine_curve", "legacy"] = "turbine_curve"
    inflow_profile: Literal["uniform", "power_law"] = "uniform"
    shear_exponent: float = 0.14
    thrust_yaw_exponent: float = _DEFAULT_EMPIRICAL["thrust_yaw_exponent"]
    power_yaw_exponent: float = _DEFAULT_EMPIRICAL["power_yaw_exponent"]
    physical_deflection_offset_diameters: float = _DEFAULT_EMPIRICAL["physical_deflection_offset_diameters"]
    near_wake_turbulence_coefficient: float = _DEFAULT_EMPIRICAL["near_wake_turbulence_coefficient"]
    near_wake_turbulence_offset: float = _DEFAULT_EMPIRICAL["near_wake_turbulence_offset"]
    # Empirical constants inherited from NearWake_Length in Wake_Cmp.m.
    near_wake_momentum_sqrt_offset: float = _DEFAULT_EMPIRICAL["near_wake_momentum_sqrt_offset"]
    near_wake_momentum_denominator: float = _DEFAULT_EMPIRICAL["near_wake_momentum_denominator"]
    near_wake_rotation_coefficient: float = _DEFAULT_EMPIRICAL["near_wake_rotation_coefficient"]
    near_wake_shape_a_offset: float = _DEFAULT_EMPIRICAL["near_wake_shape_a_offset"]
    near_wake_shape_a_slope: float = _DEFAULT_EMPIRICAL["near_wake_shape_a_slope"]
    near_wake_shape_b_offset: float = _DEFAULT_EMPIRICAL["near_wake_shape_b_offset"]
    near_wake_shape_b_slope: float = _DEFAULT_EMPIRICAL["near_wake_shape_b_slope"]
    initial_wake_width_coefficient: float = _DEFAULT_EMPIRICAL["initial_wake_width_coefficient"]
    wake_expansion_ti_coefficient: float = _DEFAULT_EMPIRICAL["wake_expansion_ti_coefficient"]
    wake_expansion_offset: float = _DEFAULT_EMPIRICAL["wake_expansion_offset"]
    added_turbulence_coefficient: float = _DEFAULT_EMPIRICAL["added_turbulence_coefficient"]
    added_turbulence_induction_exponent: float = _DEFAULT_EMPIRICAL["added_turbulence_induction_exponent"]
    added_turbulence_ambient_ti_exponent: float = _DEFAULT_EMPIRICAL["added_turbulence_ambient_ti_exponent"]
    added_turbulence_distance_exponent: float = _DEFAULT_EMPIRICAL["added_turbulence_distance_exponent"]
    blade_count: int = 3
    tip_speed_ratio: float = 3.5
    tip_speed_ratio_mode: Literal["fixed", "scheduled"] = "fixed"
    minimum_radicand: float = 1.0e-12
    maximum_yaw_deg: float = 30.0
    ambient_turbulence_intensity: float = 0.077

    @classmethod
    def from_set(cls, name: ParameterSetName = DEFAULT_PARAMETER_SET, **overrides: Any) -> PhysicalParameters:
        """Select installed coefficients, with explicit physical-setting overrides.

        ``set_legacy`` is the original MATLAB vector; ``set_fit`` is the
        fitted 16-coefficient LES/in-line calibration. Plain construction
        uses ``set_legacy``. Overrides use the same field
        names as this dataclass; numerical settings are configured separately.
        """
        return cls(**{**empirical_coefficients(name), **overrides})

    def __post_init__(self) -> None:
        if self.tip_speed_ratio_mode not in {"fixed", "scheduled"}:
            raise ValueError("tip_speed_ratio_mode must be 'fixed' or 'scheduled'.")
        if self.inflow_profile not in {"uniform", "power_law"}:
            raise ValueError("inflow_profile must be 'uniform' or 'power_law'.")
        if not math.isfinite(self.shear_exponent) or self.shear_exponent < 0.0:
            raise ValueError("shear_exponent must be finite and non-negative.")


@dataclass(frozen=True)
class NumericalParameters:
    """Fixed numerical settings for reference and differentiable models."""

    rotor_grid_points_per_axis: int = 10
    reference_axial_step_diameters: float = 0.20
    reference_secondary_steering_iterations: int = 20
    reference_convection_iterations: int = 10
    smooth_fixed_point_iterations: int = 12
    # None solves the inner convection quadratic. An integer replays fixed updates.
    smooth_convection_iterations: int | None = 2
    smooth_deflection_integration_points: int = 24
    smooth_upstream_temperature_diameters: float = 0.10
    smooth_crosswind_temperature_diameters: float = 0.10
    smooth_wake_cutoff_sigma: float = 4.0
    smooth_distance_floor_diameters: float = 0.25
