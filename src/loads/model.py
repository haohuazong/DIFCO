"""Differentiable V80 blade-root fatigue model driven by a physical BEM layer."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import torch
import torch.nn.functional as functional
import yaml
from scipy.stats import norm
from torch import Tensor

from difco.core.types import BladePointResult, WindState
from difco.wake.differentiable import DifferentiableFarmModel
from difco.wake.inflow import turbine_hub_height_m

from .bem import DifferentiableBEM
from .config import LoadConstraintParameters
from .data import OperatingSchedule, V80AerodynamicData
from .fatigue import spectral_fatigue_channel
from .turbulence import (
    generate_azimuth_timed_kaimal_history,
    generate_filtered_kaimal_history,
)
from .types import BEMResult, FatigueResult, LoadStateHistories


@dataclass(frozen=True)
class V80LoadData:
    """Unified YAML aerodynamics plus a screening-level root surrogate."""

    aerodynamic: V80AerodynamicData
    blade_mass_kg: float
    root_outer_radius_m: float
    root_wall_thickness_m: float
    root_inner_radius_m: float
    root_cross_section_area_m2: float
    root_second_moment_area_flap_m4: float
    root_second_moment_area_edge_m4: float
    root_polar_second_moment_area_m4: float
    root_section_modulus_flap_m3: float
    root_section_modulus_edge_m3: float
    blade_center_of_mass_m: float
    shaft_tilt_deg: float
    ultimate_stress_pa: float
    structural_fidelity: str

    @classmethod
    def from_sources(
        cls,
        reference_turbine_path: Path,
        structural_data_directory: Path | None = None,
    ) -> "V80LoadData":
        """Load YAML aerodynamics/root surrogate and optional structural overrides."""

        aerodynamic = V80AerodynamicData.from_yaml(reference_turbine_path)
        source = Path(reference_turbine_path).expanduser().resolve()
        document = yaml.safe_load(source.read_text(encoding="utf-8"))
        try:
            surrogate = document["blade_root_structural_surrogate"]
            root = surrogate["scaled_v80_root_section"]
            fatigue = surrogate["fatigue_model_inputs"]
            values: dict[str, float | str] = {
                "blade_mass_kg": float(fatigue["blade_mass_kg"]),
                "root_outer_radius_m": float(root["outer_radius_m"]),
                "root_wall_thickness_m": float(root["equivalent_wall_thickness_m"]),
                "root_inner_radius_m": float(root["inner_radius_m"]),
                "root_cross_section_area_m2": float(root["cross_section_area_m2"]),
                "root_second_moment_area_flap_m4": float(
                    root["second_moment_area_flap_m4"]
                ),
                "root_second_moment_area_edge_m4": float(
                    root["second_moment_area_edge_m4"]
                ),
                "root_polar_second_moment_area_m4": float(
                    root["polar_second_moment_area_m4"]
                ),
                "root_section_modulus_flap_m3": float(root["section_modulus_flap_m3"]),
                "root_section_modulus_edge_m3": float(root["section_modulus_edge_m3"]),
                "blade_center_of_mass_m": float(fatigue["blade_center_of_mass_m"]),
                "shaft_tilt_deg": float(fatigue["shaft_tilt_deg"]),
                "ultimate_stress_pa": float(fatigue["ultimate_stress_pa"]),
                "structural_fidelity": str(surrogate["status"]),
            }
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Missing or malformed blade_root_structural_surrogate in {source}."
            ) from error

        overrides: dict[str, float] = {}
        if structural_data_directory is not None:
            candidate = Path(structural_data_directory) / "v80_load_parameters.json"
            if candidate.is_file():
                raw = json.loads(candidate.read_text(encoding="utf-8"))
                for key in (
                    "blade_mass_kg",
                    "root_outer_radius_m",
                    "root_wall_thickness_m",
                    "blade_center_of_mass_m",
                    "shaft_tilt_deg",
                    "ultimate_stress_pa",
                ):
                    if key in raw:
                        overrides[key] = float(raw[key])
        geometry_overridden = any(
            key in overrides for key in ("root_outer_radius_m", "root_wall_thickness_m")
        )
        values.update(overrides)
        outer_radius_m = float(values["root_outer_radius_m"])
        wall_thickness_m = float(values["root_wall_thickness_m"])
        if geometry_overridden:
            inner_radius_m = outer_radius_m - wall_thickness_m
            second_moment_m4 = 0.25 * math.pi * (
                outer_radius_m**4 - inner_radius_m**4
            )
            values.update(
                {
                    "root_inner_radius_m": inner_radius_m,
                    "root_cross_section_area_m2": math.pi
                    * (outer_radius_m**2 - inner_radius_m**2),
                    "root_second_moment_area_flap_m4": second_moment_m4,
                    "root_second_moment_area_edge_m4": second_moment_m4,
                    "root_polar_second_moment_area_m4": 2.0 * second_moment_m4,
                    "root_section_modulus_flap_m3": second_moment_m4 / outer_radius_m,
                    "root_section_modulus_edge_m3": second_moment_m4 / outer_radius_m,
                    "structural_fidelity": str(values["structural_fidelity"])
                    + "; geometry overridden by v80_load_parameters.json",
                }
            )
        result = cls(aerodynamic=aerodynamic, **values)
        scalar_values = (
            result.blade_mass_kg,
            result.root_outer_radius_m,
            result.root_wall_thickness_m,
            result.root_inner_radius_m,
            result.root_cross_section_area_m2,
            result.root_second_moment_area_flap_m4,
            result.root_second_moment_area_edge_m4,
            result.root_polar_second_moment_area_m4,
            result.root_section_modulus_flap_m3,
            result.root_section_modulus_edge_m3,
            result.blade_center_of_mass_m,
            result.ultimate_stress_pa,
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in scalar_values):
            raise ValueError("V80 structural screening parameters must be finite and positive.")
        if result.root_wall_thickness_m >= result.root_outer_radius_m:
            raise ValueError("Blade-root wall thickness must be below the outer radius.")
        expected_inner_radius_m = result.root_outer_radius_m - result.root_wall_thickness_m
        expected_cross_section_area_m2 = math.pi * (
            result.root_outer_radius_m**2 - expected_inner_radius_m**2
        )
        expected_second_moment_m4 = 0.25 * math.pi * (
            result.root_outer_radius_m**4 - expected_inner_radius_m**4
        )
        expected_section_modulus_m3 = (
            expected_second_moment_m4 / result.root_outer_radius_m
        )
        if not math.isclose(
            result.root_inner_radius_m,
            expected_inner_radius_m,
            rel_tol=2.0e-4,
        ) or not math.isclose(
            result.root_cross_section_area_m2,
            expected_cross_section_area_m2,
            rel_tol=2.0e-4,
        ) or not math.isclose(
            result.root_second_moment_area_flap_m4,
            expected_second_moment_m4,
            rel_tol=2.0e-4,
        ):
            raise ValueError("Blade-root surrogate annulus geometry is inconsistent.")
        expected_circular_values = (
            (result.root_second_moment_area_edge_m4, expected_second_moment_m4),
            (result.root_polar_second_moment_area_m4, 2.0 * expected_second_moment_m4),
            (result.root_section_modulus_flap_m3, expected_section_modulus_m3),
            (result.root_section_modulus_edge_m3, expected_section_modulus_m3),
        )
        if any(
            not math.isclose(actual, expected, rel_tol=2.0e-4)
            for actual, expected in expected_circular_values
        ):
            raise ValueError("Blade-root circular section properties are inconsistent.")
        return result

    @classmethod
    def from_directory(cls, directory: Path) -> "V80LoadData":
        """Compatibility constructor using the repository reference YAML."""

        from difco.core.paths import V80_REFERENCE_TURBINE_PATH

        return cls.from_sources(V80_REFERENCE_TURBINE_PATH, directory)


def _fixed_standard_normal_samples(count: int, reference: Tensor) -> Tensor:
    """Return deterministic midpoint quantiles, normalized to exact mean/variance."""

    probabilities = (
        torch.arange(count, dtype=reference.dtype, device=reference.device) + 0.5
    ) / count
    values = torch.as_tensor(
        norm.ppf(probabilities.detach().cpu().numpy()),
        dtype=reference.dtype,
        device=reference.device,
    )
    return (values - values.mean()) / values.square().mean().sqrt()


class FatigueLoadModel:
    """Evaluate differentiable V80 root moments, stresses, and Miner damage."""

    def __init__(
        self,
        wake_model: DifferentiableFarmModel,
        parameters: LoadConstraintParameters,
        data: V80LoadData,
    ) -> None:
        self.wake_model = wake_model
        self.parameters = parameters
        self.data = data
        self.schedule = OperatingSchedule(data.aerodynamic)
        self.bem = DifferentiableBEM(
            data.aerodynamic,
            root_tolerance=parameters.bem_root_tolerance,
            max_iterations=parameters.bem_max_iterations,
            generator_efficiency=parameters.generator_efficiency,
            polar_out_of_range_policy=parameters.polar_out_of_range_policy,
        )

    @classmethod
    def from_config(
        cls,
        wake_model: DifferentiableFarmModel,
        parameters: LoadConstraintParameters,
    ) -> "FatigueLoadModel":
        """Build the load model; invalid/missing YAML polars are fatal."""

        if wake_model.hub_height_m is not None:
            load_hub_height_m = turbine_hub_height_m(parameters.reference_turbine_path)
            if not math.isclose(load_hub_height_m, wake_model.hub_height_m, abs_tol=1e-9):
                raise ValueError("Wake and BEM turbine YAML hub heights must match for shear.")

        data = V80LoadData.from_sources(
            parameters.reference_turbine_path,
            parameters.data_directory,
        )
        return cls(wake_model, parameters, data)

    def state_histories(
        self, positions_m: Tensor, yaw_rad: Tensor, wind_state: WindState,
        *, turbulence_sampler: Callable[[Tensor], Tensor] | None = None,
        stage_callback: Callable[[str], None] | None = None,
    ) -> LoadStateHistories:
        """Construct chronological stress histories, without any fatigue proxy.

        Optional sampler maps scheduled RPM [turbine] to normalized inflow
        [turbine,revolution,azimuth] on the same device. The default exactly
        retains the differentiable evaluator's existing sampling behavior.
        Optional callback instruments stages; production inference leaves it None.
        """

        aerodynamic = self.data.aerodynamic
        radial_positions_m = torch.as_tensor(
            aerodynamic.radial_positions_m,
            dtype=positions_m.dtype,
            device=positions_m.device,
        )
        azimuth_rad = torch.deg2rad(
            torch.as_tensor(
                self.parameters.azimuth_deg,
                dtype=positions_m.dtype,
                device=positions_m.device,
            )
        )
        blade_points = self.wake_model.evaluate_blade_point_fields(
            positions_m,
            yaw_rad,
            wind_state,
            radial_positions_m,
            azimuth_rad,
        )
        if blade_points.rotor_effective_speed_mps is None:
            raise RuntimeError("Wake model did not return rotor-effective speed for BEM control.")
        rpm, pitch_rad = self.schedule.evaluate(blade_points.rotor_effective_speed_mps)
        if self.parameters.fixed_rotor_speed_rpm is not None:
            rpm = torch.full_like(rpm, self.parameters.fixed_rotor_speed_rpm)
        if self.parameters.fixed_blade_pitch_deg is not None:
            pitch_rad = torch.full_like(
                pitch_rad, math.radians(self.parameters.fixed_blade_pitch_deg)
            )
        if turbulence_sampler is not None:
            sample_grid = turbulence_sampler(rpm).permute(0, 2, 1)
            turbulence_factor = sample_grid[:, :, None, :]
        elif self.parameters.turbulence_sample_mode == "kaimal_azimuth_timed":
            history = generate_azimuth_timed_kaimal_history(
                wind_state.speed_mps,
                wind_state.turbulence_intensity,
                rpm,
                azimuth_count=len(self.parameters.azimuth_deg),
                rotation_count=self.parameters.turbulence_sample_count,
                minimum_schedule_rpm=min(aerodynamic.schedule_rpm),
                longitudinal_length_scale_m=(
                    self.parameters.turbulence_longitudinal_length_scale_m
                ),
                fine_dt_s=self.parameters.turbulence_fine_dt_s,
                seed=self.parameters.turbulence_seed,
            )
            sample_grid = history.standardized_samples_by_turbine.permute(0, 2, 1)
            turbulence_factor = sample_grid[:, :, None, :]
        elif self.parameters.turbulence_sample_mode == "kaimal_filtered":
            history = generate_filtered_kaimal_history(
                wind_state.speed_mps,
                wind_state.turbulence_intensity,
                rotation_count=self.parameters.turbulence_sample_count,
                nominal_rotor_speed_rpm=self.parameters.nominal_rotor_speed_rpm,
                longitudinal_length_scale_m=(
                    self.parameters.turbulence_longitudinal_length_scale_m
                ),
                fine_dt_s=self.parameters.turbulence_fine_dt_s,
                seed=self.parameters.turbulence_seed,
            )
            samples = torch.as_tensor(
                history.standardized_samples,
                dtype=positions_m.dtype,
                device=positions_m.device,
            )
            turbulence_factor = samples[None, None, None, :]
        else:
            samples = _fixed_standard_normal_samples(
                self.parameters.turbulence_sample_count, positions_m
            )
            turbulence_factor = samples[None, None, None, :]
        local_speed_mps = blade_points.mean_speed_mps[:, :, :, None] * (
            1.0
            + blade_points.turbulence_intensity[:, :, :, None]
            * turbulence_factor
        )
        local_speed_mps = functional.softplus(local_speed_mps / 0.05) * 0.05
        if stage_callback is not None:
            stage_callback("wake_inflow")
        bem_result = self.bem.evaluate(
            local_speed_mps,
            blade_points.rotor_effective_speed_mps,
            yaw_rad,
            azimuth_rad,
            rpm,
            pitch_rad,
            shaft_tilt_deg=self.data.shaft_tilt_deg,
        )

        gravity_edge_moment_nm = (
            self.data.blade_mass_kg
            * 9.80665
            * self.data.blade_center_of_mass_m
            * torch.sin(azimuth_rad)[None, :, None]
            * math.cos(math.radians(aerodynamic.precone_deg))
            * math.cos(math.radians(self.data.shaft_tilt_deg))
        )
        flap_moment_nm = bem_result.flap_moment_nm + gravity_edge_moment_nm * torch.sin(
            pitch_rad
        )[:, None, None]
        edge_moment_nm = bem_result.edge_aero_moment_nm + gravity_edge_moment_nm * torch.cos(
            pitch_rad
        )[:, None, None]

        inertia_m4 = self.data.root_second_moment_area_flap_m4
        location_angles_rad = torch.linspace(
            -0.5 * math.pi,
            0.5 * math.pi,
            self.parameters.root_stress_location_count,
            dtype=positions_m.dtype,
            device=positions_m.device,
        )
        root_x_m = self.data.root_outer_radius_m * torch.cos(location_angles_rad)
        root_z_m = self.data.root_outer_radius_m * torch.sin(location_angles_rad)
        stress_pa = (
            edge_moment_nm[:, None, :, :] * root_x_m[None, :, None, None]
            + flap_moment_nm[:, None, :, :] * root_z_m[None, :, None, None]
        ) / inertia_m4
        stress_history_pa = stress_pa.permute(0, 1, 3, 2).reshape(
            positions_m.shape[0], self.parameters.root_stress_location_count, -1
        )

        omega_rad_per_s = rpm * (2.0 * math.pi / 60.0)
        simulation_duration_s = (
            self.parameters.turbulence_sample_count * (2.0 * math.pi) / omega_rad_per_s
        )

        combined_periodic_pa = stress_pa.permute(0, 1, 3, 2)
        flap_periodic_pa = (
            flap_moment_nm / self.data.root_section_modulus_flap_m3
        )[:, None, :, :].permute(0, 1, 3, 2)
        edge_periodic_pa = (
            edge_moment_nm / self.data.root_section_modulus_edge_m3
        )[:, None, :, :].permute(0, 1, 3, 2)
        if stage_callback is not None:
            stage_callback("bem_stress")
        return LoadStateHistories(
            combined_periodic_pa, flap_periodic_pa, edge_periodic_pa,
            simulation_duration_s, rpm, blade_points, bem_result,
        )

    def _state_damage(
        self,
        positions_m: Tensor,
        yaw_rad: Tensor,
        wind_state: WindState,
    ) -> tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        BladePointResult,
        BEMResult,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
    ]:
        """Return Miner damage, stress history, inflow, and BEM diagnostics."""

        history = self.state_histories(positions_m, yaw_rad, wind_state)
        combined_periodic_pa = history.combined_periodic_pa
        flap_periodic_pa = history.flapwise_periodic_pa
        edge_periodic_pa = history.edgewise_periodic_pa
        simulation_duration_s = history.duration_s
        rpm = history.rpm
        blade_points = history.blade_points
        bem_result = history.bem_result
        stress_history_pa = combined_periodic_pa.flatten(-2)
        channel_kwargs = {
            "sn_slope": self.parameters.sn_slope,
            "ultimate_stress_pa": self.data.ultimate_stress_pa,
            "safety_factor": self.parameters.safety_factor,
            "lifetime_years": self.parameters.lifetime_years,
            "smoothing_pa": self.parameters.stress_range_smoothing_pa,
            "reference_frequency_hz": self.parameters.del_reference_frequency_hz,
        }
        combined = spectral_fatigue_channel(
            combined_periodic_pa, rpm, **channel_kwargs
        )
        flapwise = spectral_fatigue_channel(
            flap_periodic_pa, rpm, **channel_kwargs
        )
        edgewise = spectral_fatigue_channel(
            edge_periodic_pa, rpm, **channel_kwargs
        )
        return (
            combined.damage_by_turbine,
            stress_history_pa,
            simulation_duration_s,
            blade_points,
            bem_result,
            flapwise.damage_by_turbine,
            edgewise.damage_by_turbine,
            combined.del_by_turbine,
            flapwise.del_by_turbine,
            edgewise.del_by_turbine,
            combined_periodic_pa,
            flap_periodic_pa,
            edge_periodic_pa,
        )

    def evaluate_wind_rose(
        self,
        positions_m: Tensor,
        yaw_rad_by_state: Tensor,
        wind_states: Sequence[WindState],
    ) -> FatigueResult:
        """Probability-weighted Miner damage for fixed yaw by wind state."""

        if yaw_rad_by_state.ndim != 2 or yaw_rad_by_state.shape[0] != len(wind_states):
            raise ValueError("yaw_rad_by_state must have shape [n_states, n_turbines].")
        if yaw_rad_by_state.shape[1] != positions_m.shape[0]:
            raise ValueError("One yaw value per turbine is required in every wind state.")
        state_values = [
            self._state_damage(positions_m, yaw_rad_by_state[index], state)
            for index, state in enumerate(wind_states)
        ]
        damage_by_state = torch.stack([value[0] for value in state_values])
        stress_history = torch.stack([value[1] for value in state_values])
        simulation_duration_s = torch.stack([value[2] for value in state_values])
        periodic_stress_pa = torch.stack([value[10] for value in state_values])
        flapwise_periodic_stress_pa = torch.stack(
            [value[11] for value in state_values]
        )
        edgewise_periodic_stress_pa = torch.stack(
            [value[12] for value in state_values]
        )
        probabilities = torch.as_tensor(
            [state.probability for state in wind_states],
            dtype=positions_m.dtype,
            device=positions_m.device,
        )
        if bool((probabilities < 0.0).any().detach()) or bool(
            (probabilities.sum() <= 0.0).detach()
        ):
            raise ValueError("Wind-state probabilities must be non-negative and nonzero.")
        probability_sum = probabilities.sum()
        if self.parameters.probability_mode == "conditional":
            probabilities = probabilities / probability_sum
        elif bool((probability_sum > 1.0 + 1.0e-8).detach()):
            raise ValueError(
                "Absolute wind-state probabilities must not sum above one."
            )
        flapwise_damage_by_state = torch.stack([value[5] for value in state_values])
        edgewise_damage_by_state = torch.stack([value[6] for value in state_values])
        combined_del_by_state = torch.stack([value[7] for value in state_values])
        flapwise_del_by_state = torch.stack([value[8] for value in state_values])
        edgewise_del_by_state = torch.stack([value[9] for value in state_values])
        del_power = 1.0 / self.parameters.sn_slope
        return FatigueResult(
            damage_by_turbine=(damage_by_state * probabilities[:, None]).sum(dim=0),
            damage_by_state=damage_by_state,
            state_probabilities=probabilities,
            stress_history_pa_by_state=stress_history,
            simulation_duration_s_by_state=simulation_duration_s,
            blade_point_results=[value[3] for value in state_values],
            bem_results=[value[4] for value in state_values],
            periodic_stress_pa_by_state=periodic_stress_pa,
            flapwise_periodic_stress_pa_by_state=flapwise_periodic_stress_pa,
            edgewise_periodic_stress_pa_by_state=edgewise_periodic_stress_pa,
            flapwise_damage_by_turbine=(
                flapwise_damage_by_state * probabilities[:, None]
            ).sum(dim=0),
            flapwise_damage_by_state=flapwise_damage_by_state,
            edgewise_damage_by_turbine=(
                edgewise_damage_by_state * probabilities[:, None]
            ).sum(dim=0),
            edgewise_damage_by_state=edgewise_damage_by_state,
            combined_del_pa_by_turbine=(
                combined_del_by_state.pow(self.parameters.sn_slope)
                * probabilities[:, None]
            ).sum(dim=0).pow(del_power),
            flapwise_del_pa_by_turbine=(
                flapwise_del_by_state.pow(self.parameters.sn_slope)
                * probabilities[:, None]
            ).sum(dim=0).pow(del_power),
            edgewise_del_pa_by_turbine=(
                edgewise_del_by_state.pow(self.parameters.sn_slope)
                * probabilities[:, None]
            ).sum(dim=0).pow(del_power),
        )
