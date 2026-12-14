"""Configuration for the optional V80 fatigue-load model."""

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from difco.core.paths import V80_REFERENCE_TURBINE_PATH


@dataclass(frozen=True)
class LoadConstraintParameters:
    """Configuration of the optional differentiable V80 Miner-damage model."""

    enabled: bool = False
    constraint_enabled: bool = True
    constraint_metric: Literal["damage", "channel_del"] = "damage"
    reference_flapwise_del_pa: float | None = None
    reference_edgewise_del_pa: float | None = None
    detached_audit_required: bool = False
    data_directory: Path | None = None
    reference_turbine_path: Path = field(
        default_factory=lambda: V80_REFERENCE_TURBINE_PATH
    )
    azimuth_deg: tuple[float, ...] = tuple(90.0 + 30.0 * index for index in range(12))
    turbulence_sample_mode: Literal[
        "kaimal_azimuth_timed", "kaimal_filtered", "gaussian_quantiles"
    ] = "kaimal_azimuth_timed"
    turbulence_sample_count: int = 64
    nominal_rotor_speed_rpm: float = 16.7  # Historical kaimal_filtered mode only.
    fixed_rotor_speed_rpm: float | None = None
    fixed_blade_pitch_deg: float | None = None
    turbulence_longitudinal_length_scale_m: float = 340.2
    turbulence_fine_dt_s: float = 0.1
    turbulence_seed: int = 42
    root_stress_location_count: int = 50
    sn_slope: float = 10.0
    safety_factor: float = 2.0
    lifetime_years: float = 25.0
    maximum_damage: float = 1.0
    stress_range_smoothing_pa: float = 1.0e3
    bem_root_tolerance: float = 1.0e-10
    bem_max_iterations: int = 60
    polar_out_of_range_policy: Literal[
        "error", "endpoint_hold_within_2deg", "endpoint_hold_within_3deg",
        "spline_continuation_within_2deg"
    ] = "error"
    generator_efficiency: float = 0.944
    probability_mode: Literal["conditional", "absolute"] = "conditional"
    del_reference_frequency_hz: float = 1.0

    def __post_init__(self) -> None:
        """Reject incomplete sampling and non-physical numerical settings."""

        if len(self.azimuth_deg) < 2:
            raise ValueError("At least two blade azimuths are required.")
        normalized = tuple(float(value) % 360.0 for value in self.azimuth_deg)
        if len(set(normalized)) != len(normalized):
            raise ValueError("Blade azimuth samples must be distinct.")
        steps = tuple(
            (normalized[(index + 1) % len(normalized)] - normalized[index]) % 360.0
            for index in range(len(normalized))
        )
        expected_step = 360.0 / len(normalized)
        if any(not math.isclose(step, expected_step, abs_tol=1.0e-8) for step in steps):
            raise ValueError(
                "Blade azimuths must be ordered as one uniformly spaced revolution."
            )
        if self.turbulence_sample_count < 2:
            raise ValueError("At least two deterministic turbulence samples are required.")
        if self.fixed_rotor_speed_rpm is not None and (
            not math.isfinite(self.fixed_rotor_speed_rpm) or self.fixed_rotor_speed_rpm <= 0.0
        ):
            raise ValueError("Fixed rotor speed must be finite and positive.")
        if self.fixed_blade_pitch_deg is not None and not math.isfinite(self.fixed_blade_pitch_deg):
            raise ValueError("Fixed blade pitch must be finite.")
        if self.turbulence_sample_mode not in {
            "kaimal_azimuth_timed", "kaimal_filtered", "gaussian_quantiles"
        }:
            raise ValueError("Unsupported turbulence sample mode.")
        if not all(
            math.isfinite(value) and value > 0.0
            for value in (
                self.nominal_rotor_speed_rpm,
                self.turbulence_longitudinal_length_scale_m,
                self.turbulence_fine_dt_s,
            )
        ):
            raise ValueError("Kaimal RPM, length scale, and fine time step must be positive.")
        if self.root_stress_location_count < 2:
            raise ValueError("At least two blade-root stress locations are required.")
        if self.bem_root_tolerance <= 0.0 or self.bem_max_iterations < 1:
            raise ValueError("BEM root tolerance and iteration count must be positive.")
        if self.polar_out_of_range_policy not in {
            "error", "endpoint_hold_within_2deg", "endpoint_hold_within_3deg",
            "spline_continuation_within_2deg"
        }:
            raise ValueError("Unsupported polar_out_of_range_policy.")
        if not 0.0 < self.generator_efficiency <= 1.0:
            raise ValueError("generator_efficiency must lie in (0, 1].")
        if self.probability_mode not in {"conditional", "absolute"}:
            raise ValueError("probability_mode must be 'conditional' or 'absolute'.")
        if self.del_reference_frequency_hz <= 0.0:
            raise ValueError("del_reference_frequency_hz must be positive.")
        if self.constraint_metric not in {"damage", "channel_del"}:
            raise ValueError("constraint_metric must be 'damage' or 'channel_del'.")
        for name, value in (
            ("reference_flapwise_del_pa", self.reference_flapwise_del_pa),
            ("reference_edgewise_del_pa", self.reference_edgewise_del_pa),
        ):
            if value is not None and (not math.isfinite(value) or value <= 0.0):
                raise ValueError(f"{name} must be finite and positive when supplied.")
        if (self.reference_flapwise_del_pa is None) != (
            self.reference_edgewise_del_pa is None
        ):
            raise ValueError("Both channel DEL references must be supplied together.")
