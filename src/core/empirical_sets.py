"""The two installed empirical wake-coefficient sets.

set_fit is the MATLAB-initialized, 400-update LES/in-line fit.
Only coefficients are selected: geometry, inflow, turbine curves and numerical
settings are not changed. Historical fitted runs are not selectable presets.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Literal

ParameterSetName = Literal["set_legacy", "set_fit"]
DEFAULT_PARAMETER_SET: ParameterSetName = "set_legacy"
AVAILABLE_PARAMETER_SETS: tuple[ParameterSetName, ...] = ("set_fit", "set_legacy")

_SET_LEGACY = MappingProxyType({
    "wake_expansion_ti_coefficient": 0.35,
    "wake_expansion_offset": 0.004,
    "initial_wake_width_coefficient": 0.35,
    "near_wake_turbulence_coefficient": 2.5,
    "near_wake_turbulence_offset": 0.005,
    "near_wake_momentum_sqrt_offset": 1.49,
    "near_wake_momentum_denominator": 9.76,
    "near_wake_rotation_coefficient": 0.012,
    "near_wake_shape_a_offset": 0.214,
    "near_wake_shape_a_slope": 0.144,
    "near_wake_shape_b_offset": 0.134,
    "near_wake_shape_b_slope": 0.124,
    "added_turbulence_coefficient": 0.73,
    "added_turbulence_induction_exponent": 0.8325,
    "added_turbulence_ambient_ti_exponent": 0.0325,
    "added_turbulence_distance_exponent": -0.32,
    "thrust_yaw_exponent": 1.8,
    "power_yaw_exponent": 3.0,
    "physical_deflection_offset_diameters": 0.1
})

_SET_FIT = MappingProxyType({
    "initial_wake_width_coefficient": 0.35,
    "power_yaw_exponent": 3.0,
    "thrust_yaw_exponent": 1.8,
    "wake_expansion_ti_coefficient": 0.23634621265640643,
    "wake_expansion_offset": 0.002676625755987912,
    "near_wake_turbulence_coefficient": 3.4795159430449267,
    "near_wake_turbulence_offset": 0.006897571031980268,
    "near_wake_momentum_sqrt_offset": 2.0545665910773376,
    "near_wake_momentum_denominator": 5.723736262380394,
    "near_wake_rotation_coefficient": 0.01630365528370174,
    "near_wake_shape_a_offset": 0.12778672670855984,
    "near_wake_shape_a_slope": 0.08734752070863112,
    "near_wake_shape_b_offset": 0.188048805083874,
    "near_wake_shape_b_slope": 0.1729408452572075,
    "added_turbulence_coefficient": 0.9791321805511555,
    "added_turbulence_induction_exponent": 0.5063071025820978,
    "added_turbulence_ambient_ti_exponent": 0.020346374856743635,
    "added_turbulence_distance_exponent": -0.40300981816209624,
    "physical_deflection_offset_diameters": 0.05245854811147244
})

SET_FIT_PROVENANCE = MappingProxyType({
    "name": "set_fit",
    "campaign": "les_inline_empirical16_matlab50_tsr_20261120",
    "best_iteration": 400,
    "source_commit": "81ad6f8da8243ece1d894442aaad8ae9d6abfeab",
    "les_tip_speed_ratio": 8.469,
    "wire_tip_speed_ratio": 3.8,
    "calibration_scope": "67 Horns Rev LES directions at 8 m/s, TI 0.077, curve power/thrust, TSR 8.469; 289 three-turbine in-line WIRE yaw cases at 4.9 m/s, TI 0.071, constant CT 0.82, legacy power, TSR 3.8. No partial-wake training or held-out validation."
})


def empirical_coefficients(name: ParameterSetName) -> dict[str, float]:
    """Return a fresh coefficient dictionary; reject obsolete or unknown aliases."""
    if name == "set_legacy":
        return dict(_SET_LEGACY)
    if name == "set_fit":
        return dict(_SET_FIT)
    raise ValueError(f"Unknown empirical parameter set {name!r}; choose {AVAILABLE_PARAMETER_SETS}.")
