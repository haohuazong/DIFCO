"""Fixed-shape differentiable wind-farm model for yaw and layout gradients."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from difco.core.config import NumericalParameters, PhysicalParameters
from difco.core.types import BladePointResult, FarmResult, WindRoseResult, WindState
from difco.geometry.wind_frame import pairwise_separations, rotate_to_wind_frame

from .deflection import (
    integrated_deflection_m,
    smooth_positive_streamwise_distance,
    transverse_induction_mps,
)
from .expansion import wake_terms
from .inflow import power_law_speed, turbine_hub_height_m
from .thrust import ThrustCurve
from .power import PowerCurve, curve_power, power_equivalent_speed
from .superposition import (
    gaussian_mixture_convection_speed_mps,
    rotor_disk_quadrature,
    smooth_wake_gate,
)


def _to_tensor(
    value: Tensor | Sequence[float] | float,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    if isinstance(value, Tensor):
        return value.to(dtype=dtype, device=device)
    return torch.as_tensor(value, dtype=dtype, device=device)


def _turbine_vector(
    value: Tensor | Sequence[float] | float | None,
    count: int,
    default: float,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    vector = _to_tensor(default if value is None else value, dtype=dtype, device=device)
    if vector.ndim == 0:
        return vector.expand(count)
    if vector.shape != (count,):
        raise ValueError(f"Expected a scalar or a vector with shape [{count}].")
    return vector


class DifferentiableFarmModel:
    """Smooth all-pairs model suitable for PyTorch layout derivatives.

    This model retains the supplied analytical wake relations while replacing
    sorting, hard source selection, variable grids, and early exits with fixed
    tensor operations. Its secondary steering, source inflow, and global
    convection fields use prescribed unrolled iteration counts. Global
    convection follows the MATLAB Novel weighting but evaluates Gaussian-plane
    integrals analytically, so location and yaw derivatives remain available.
    It must be compared with ReferenceFarmPowerModel once MATLAB golden data
    are available.
    """

    def __init__(
        self,
        physical: PhysicalParameters | None = None,
        numerical: NumericalParameters | None = None,
        *,
        gradient_checkpoint_min_turbines: int = 1,
    ) -> None:
        self.physical = physical or PhysicalParameters()
        self.numerical = numerical or NumericalParameters()
        self.hub_height_m = (
            turbine_hub_height_m(self.physical.thrust_curve_yaml)
            if self.physical.inflow_profile == "power_law" else None
        )
        if self.physical.power_mode not in {"legacy", "turbine_curve"}:
            raise ValueError("power_mode must be 'legacy' or 'turbine_curve'.")
        self.power_curve = PowerCurve(self.physical.thrust_curve_yaml) if self.physical.power_mode == "turbine_curve" else None
        if self.physical.thrust_coefficient_mode not in {"constant", "turbine_curve"}:
            raise ValueError("thrust_coefficient_mode must be 'constant' or 'turbine_curve'.")
        self.thrust_curve = (
            ThrustCurve(self.physical.thrust_curve_yaml)
            if self.physical.thrust_coefficient_mode == "turbine_curve" else None
        )
        if gradient_checkpoint_min_turbines < 1:
            raise ValueError("gradient_checkpoint_min_turbines must be positive.")
        self.gradient_checkpoint_min_turbines = gradient_checkpoint_min_turbines
        self.operating_schedule = None
        if self.physical.tip_speed_ratio_mode == "scheduled":
            from difco.loads.data import OperatingSchedule, V80AerodynamicData

            self.operating_schedule = OperatingSchedule(
                V80AerodynamicData.from_yaml(self.physical.thrust_curve_yaml)
            )

    def source_tip_speed_ratio(self, control_speed_mps: Tensor, diameter_m: Tensor) -> Tensor:
        """Return [state, turbine] or [turbine] TSR, retaining schedule gradients.

        The denominator is disk-mean incoming speed, without an additional
        yaw-cosine projection. Endpoint holding follows the pinned RPM schedule.
        """
        if self.operating_schedule is None:
            return torch.full_like(control_speed_mps, self.physical.tip_speed_ratio)
        rpm, _ = self.operating_schedule.evaluate(control_speed_mps)
        return rpm * (torch.pi / 60.0) * diameter_m / control_speed_mps.clamp_min(
            self.physical.minimum_radicand
        )

    def _initial_control_speed(self, ambient_speed: Tensor, diameter: Tensor) -> Tensor:
        if self.hub_height_m is None:
            return ambient_speed[..., None] * torch.ones_like(diameter)
        _, rotor_z, mask = rotor_disk_quadrature(
            diameter, self.numerical.rotor_grid_points_per_axis
        )
        profile = power_law_speed(torch.ones_like(rotor_z), rotor_z,
                                  self.hub_height_m, self.physical.shear_exponent)
        factor = (profile * mask).sum(dim=(-2, -1)) / mask.sum(dim=(-2, -1))
        return ambient_speed[..., None] * factor

    def _fixed_point_fields(self, *arguments: Tensor) -> dict[str, Tensor]:
        """Evaluate one fixed-point update, checkpointing only above a size threshold.

        The default threshold of one preserves the historical memory-saving
        behaviour. Offline teacher generation raises the threshold for small
        and medium farms, where retaining intermediates is faster and fits the
        available GPU memory without changing values or gradients.
        """

        turbine_count = int(arguments[0].shape[-1])
        if turbine_count >= self.gradient_checkpoint_min_turbines:
            return checkpoint(
                self._evaluate_fields,
                *arguments,
                use_reentrant=False,
            )
        return self._evaluate_fields(*arguments)

    def _aggregate_added_turbulence(
        self,
        values: Tensor,
        *,
        source_dimension: int,
    ) -> Tensor:
        return values.max(dim=source_dimension).values.clamp_min(0.0)

    def _solve_wake_state(
        self,
        positions_m: Tensor,
        yaw_rad: Tensor,
        wind_state: WindState,
        *,
        diameters_m: Tensor | Sequence[float] | float | None = None,
        thrust_coefficients: Tensor | Sequence[float] | float | None = None,
    ) -> dict[str, Tensor | dict[str, Tensor]]:
        """Solve one smooth wake state and retain fields for secondary sampling."""

        if positions_m.ndim != 2 or positions_m.shape[-1] != 2:
            raise ValueError("positions_m must have shape [n_turbines, 2].")
        if not positions_m.is_floating_point():
            positions_m = positions_m.to(torch.float64)
        dtype = positions_m.dtype
        device = positions_m.device
        count = positions_m.shape[0]
        yaw = _to_tensor(yaw_rad, dtype=dtype, device=device)
        if yaw.shape != (count,):
            raise ValueError(f"yaw_rad must have shape [{count}].")
        diameter = _turbine_vector(
            diameters_m,
            count,
            self.physical.rotor_diameter_m,
            dtype=dtype,
            device=device,
        )
        self._validate_sheared_rotor_clearance(diameter)
        ct0 = _turbine_vector(
            thrust_coefficients,
            count,
            self.physical.baseline_thrust_coefficient,
            dtype=dtype,
            device=device,
        )
        ambient_speed = torch.as_tensor(
            wind_state.speed_mps,
            dtype=dtype,
            device=device,
        )
        ambient_ti = torch.as_tensor(
            wind_state.turbulence_intensity,
            dtype=dtype,
            device=device,
        )
        if bool((ambient_speed <= 0.0).detach()):
            raise ValueError("wind_state.speed_mps must be positive.")
        if bool((ambient_ti <= 0.0).detach()):
            raise ValueError("wind_state.turbulence_intensity must be positive.")

        wind_positions = rotate_to_wind_frame(positions_m, wind_state.direction_from_deg)
        streamwise_m, crosswind_m = pairwise_separations(wind_positions)
        inflow_speed = torch.ones_like(yaw) * ambient_speed
        crossflow_speed = torch.zeros_like(yaw)
        source_turbulence = torch.ones_like(yaw) * ambient_ti
        control_speed = self._initial_control_speed(ambient_speed, diameter)
        residual = torch.zeros((), dtype=dtype, device=device)
        turbulence_residual = torch.zeros((), dtype=dtype, device=device)

        for _ in range(self.numerical.smooth_fixed_point_iterations):
            # Large farms retain a complete autograd graph through every
            # unrolled fixed-point update. Recompute each intermediate field
            # during the backward pass instead of retaining its rotor and
            # Gaussian-mixture intermediates. This preserves the exact
            # unrolled derivatives while making the 80-turbine float64 case
            # fit commodity GPU memory.
            current_ct = self.thrust_curve(inflow_speed) if thrust_coefficients is None and self.thrust_curve is not None else ct0
            fields = self._fixed_point_fields(
                streamwise_m,
                crosswind_m,
                diameter,
                current_ct,
                yaw,
                inflow_speed,
                crossflow_speed,
                source_turbulence,
                ambient_speed,
                ambient_ti,
                self.source_tip_speed_ratio(control_speed, diameter) if self.operating_schedule is not None else None,
            )
            updated_inflow = ambient_speed * fields["available_power_fraction"].pow(
                1.0 / 3.0
            )
            residual = (updated_inflow - inflow_speed).abs().max()
            updated_turbulence = fields["turbulence_intensity"]
            turbulence_residual = (
                updated_turbulence - source_turbulence
            ).abs().max()
            inflow_speed = updated_inflow
            crossflow_speed = fields["transverse_speed_mps"]
            source_turbulence = updated_turbulence
            control_speed = fields.get("rotor_control_speed_mps", updated_inflow)

        ct0 = self.thrust_curve(inflow_speed) if thrust_coefficients is None and self.thrust_curve is not None else ct0
        fields = self._evaluate_fields(
            streamwise_m,
            crosswind_m,
            diameter,
            ct0,
            yaw,
            inflow_speed,
            crossflow_speed,
            source_turbulence,
            ambient_speed,
            ambient_ti,
            self.source_tip_speed_ratio(control_speed, diameter) if self.operating_schedule is not None else None,
        )
        return {
            "yaw_rad": yaw,
            "diameter_m": diameter,
            "baseline_thrust_coefficient": ct0,
            "ambient_speed_mps": ambient_speed,
            "ambient_turbulence_intensity": ambient_ti,
            "wind_frame_positions_m": wind_positions,
            "source_inflow_mps": inflow_speed,
            "source_crossflow_mps": crossflow_speed,
            "source_turbulence_intensity": source_turbulence,
            "source_control_speed_mps": control_speed,
            "source_tip_speed_ratio": self.source_tip_speed_ratio(control_speed, diameter),
            "fixed_point_residual": residual,
            "turbulence_fixed_point_residual": turbulence_residual,
            "fields": fields,
        }

    def _solve_wake_states(
        self,
        positions_m: Tensor,
        yaw_rad_by_state: Tensor,
        wind_states: Sequence[WindState],
        *,
        diameters_m: Tensor | Sequence[float] | float | None = None,
        thrust_coefficients: Tensor | Sequence[float] | float | None = None,
    ) -> dict[str, Tensor | dict[str, Tensor]]:
        """Solve a batch of wind states with the state dimension vectorized."""

        if positions_m.ndim != 2 or positions_m.shape[-1] != 2:
            raise ValueError("positions_m must have shape [n_turbines, 2].")
        if not positions_m.is_floating_point():
            positions_m = positions_m.to(torch.float64)
        dtype = positions_m.dtype
        device = positions_m.device
        state_count = len(wind_states)
        turbine_count = positions_m.shape[0]
        yaw = _to_tensor(yaw_rad_by_state, dtype=dtype, device=device)
        if yaw.shape != (state_count, turbine_count):
            raise ValueError(
                "yaw_rad_by_state must have shape "
                f"[{state_count}, {turbine_count}]."
            )
        diameter = _turbine_vector(
            diameters_m,
            turbine_count,
            self.physical.rotor_diameter_m,
            dtype=dtype,
            device=device,
        )
        self._validate_sheared_rotor_clearance(diameter)
        ct0 = _turbine_vector(
            thrust_coefficients,
            turbine_count,
            self.physical.baseline_thrust_coefficient,
            dtype=dtype,
            device=device,
        )
        directions = torch.as_tensor(
            [state.direction_from_deg for state in wind_states],
            dtype=dtype,
            device=device,
        )
        ambient_speed = torch.as_tensor(
            [state.speed_mps for state in wind_states],
            dtype=dtype,
            device=device,
        )
        ambient_ti = torch.as_tensor(
            [state.turbulence_intensity for state in wind_states],
            dtype=dtype,
            device=device,
        )
        if bool((ambient_speed <= 0.0).any().detach()):
            raise ValueError("wind-state speeds must be positive.")
        if bool((ambient_ti <= 0.0).any().detach()):
            raise ValueError("wind-state turbulence intensities must be positive.")

        wind_positions = rotate_to_wind_frame(positions_m, directions)
        streamwise_m, crosswind_m = pairwise_separations(wind_positions)
        inflow_speed = torch.ones_like(yaw) * ambient_speed[:, None]
        crossflow_speed = torch.zeros_like(yaw)
        source_turbulence = torch.ones_like(yaw) * ambient_ti[:, None]
        control_speed = self._initial_control_speed(ambient_speed, diameter)
        residual = torch.zeros((state_count,), dtype=dtype, device=device)
        turbulence_residual = torch.zeros(
            (state_count,), dtype=dtype, device=device
        )

        for _ in range(self.numerical.smooth_fixed_point_iterations):
            current_ct = self.thrust_curve(inflow_speed) if thrust_coefficients is None and self.thrust_curve is not None else ct0
            fields = self._fixed_point_fields(
                streamwise_m,
                crosswind_m,
                diameter,
                current_ct,
                yaw,
                inflow_speed,
                crossflow_speed,
                source_turbulence,
                ambient_speed,
                ambient_ti,
                self.source_tip_speed_ratio(control_speed, diameter) if self.operating_schedule is not None else None,
            )
            updated_inflow = ambient_speed[:, None] * fields[
                "available_power_fraction"
            ].pow(1.0 / 3.0)
            residual = (updated_inflow - inflow_speed).abs().amax(dim=-1)
            updated_turbulence = fields["turbulence_intensity"]
            turbulence_residual = (
                updated_turbulence - source_turbulence
            ).abs().amax(dim=-1)
            inflow_speed = updated_inflow
            crossflow_speed = fields["transverse_speed_mps"]
            source_turbulence = updated_turbulence
            control_speed = fields.get("rotor_control_speed_mps", updated_inflow)

        ct0 = self.thrust_curve(inflow_speed) if thrust_coefficients is None and self.thrust_curve is not None else ct0
        fields = self._evaluate_fields(
            streamwise_m,
            crosswind_m,
            diameter,
            ct0,
            yaw,
            inflow_speed,
            crossflow_speed,
            source_turbulence,
            ambient_speed,
            ambient_ti,
            self.source_tip_speed_ratio(control_speed, diameter) if self.operating_schedule is not None else None,
        )
        return {
            "yaw_rad": yaw,
            "diameter_m": diameter,
            "baseline_thrust_coefficient": ct0,
            "ambient_speed_mps": ambient_speed,
            "ambient_turbulence_intensity": ambient_ti,
            "wind_frame_positions_m": wind_positions,
            "source_inflow_mps": inflow_speed,
            "source_crossflow_mps": crossflow_speed,
            "source_turbulence_intensity": source_turbulence,
            "source_control_speed_mps": control_speed,
            "source_tip_speed_ratio": self.source_tip_speed_ratio(control_speed, diameter),
            "fixed_point_residual": residual,
            "turbulence_fixed_point_residual": turbulence_residual,
            "fields": fields,
        }

    def evaluate(
        self,
        positions_m: Tensor,
        yaw_rad: Tensor,
        wind_state: WindState,
        *,
        diameters_m: Tensor | Sequence[float] | float | None = None,
        thrust_coefficients: Tensor | Sequence[float] | float | None = None,
    ) -> FarmResult:
        """Evaluate one steady wind state.

        positions_m has shape [N, 2] in map coordinates and can require
        gradients. yaw_rad has shape [N] and can require gradients. Outputs
        retain the input turbine order.
        """

        solution = self.solve_wake_state(
            positions_m,
            yaw_rad,
            wind_state,
            diameters_m=diameters_m,
            thrust_coefficients=thrust_coefficients,
        )
        return self.farm_result_from_solution(solution)

    def solve_wake_state(
        self,
        positions_m: Tensor,
        yaw_rad: Tensor,
        wind_state: WindState,
        *,
        diameters_m: Tensor | Sequence[float] | float | None = None,
        thrust_coefficients: Tensor | Sequence[float] | float | None = None,
    ) -> dict[str, Tensor | dict[str, Tensor]]:
        """Solve a state once for power and differentiable secondary sampling.

        The returned tensors retain their autograd graph and belong to this
        exact layout, yaw and wind state; callers must not reuse them after an
        optimizer update.
        """
        return self._solve_wake_state(
            positions_m, yaw_rad, wind_state,
            diameters_m=diameters_m, thrust_coefficients=thrust_coefficients,
        )

    def farm_result_from_solution(
        self, solution: dict[str, Tensor | dict[str, Tensor]]
    ) -> FarmResult:
        """Build the single-state power result from a solved wake state."""
        yaw = solution["yaw_rad"]
        fields = solution["fields"]
        assert isinstance(yaw, Tensor)
        assert isinstance(fields, dict)
        direct_yaw_factor = torch.cos(yaw).clamp_min(
            self.physical.minimum_radicand
        ).pow(self.physical.power_yaw_exponent)
        isolated_speed = (fields["isolated_power_equivalent_speed_mps"]
                          if self.hub_height_m is not None else solution["ambient_speed_mps"])
        legacy_fraction = (fields["evaluation_power_fraction"]
                           if self.hub_height_m is not None else fields["available_power_fraction"])
        power, fraction, valid = (curve_power(self.power_curve, fields["power_equivalent_speed_mps"], isolated_speed, direct_yaw_factor)
                                  if self.power_curve is not None else (None, legacy_fraction * direct_yaw_factor, None))
        return FarmResult(
            power_fraction=fraction,
            turbine_power_mw=power,
            power_fraction_defined=valid,
            power_equivalent_speed_mps=fields["power_equivalent_speed_mps"],
            available_power_fraction=fields["available_power_fraction"],
            effective_speed_mps=fields["effective_speed_mps"],
            transverse_speed_mps=fields["transverse_speed_mps"],
            turbulence_intensity=fields["turbulence_intensity"],
            wind_frame_positions_m=solution["wind_frame_positions_m"],
            convection_speed_mps=fields["convection_speed_mps"],
            pairwise_gate=fields["gate"],
            fixed_point_residual=solution["fixed_point_residual"],
            turbulence_fixed_point_residual=solution[
                "turbulence_fixed_point_residual"
            ],
        )

    def evaluate_blade_point_fields(
        self,
        positions_m: Tensor,
        yaw_rad: Tensor,
        wind_state: WindState,
        radial_positions_m: Tensor | Sequence[float],
        azimuth_rad: Tensor | Sequence[float],
    ) -> BladePointResult:
        """Sample the converged wake field at fixed yawed blade points.

        The convention reproduces FLOWFarm's ``find_xyz_simple``: at radius
        ``r`` and azimuth ``psi``, a target blade point is displaced by
        ``(-r sin(gamma) sin(psi), -r cos(gamma) sin(psi), r cos(psi))`` in
        wind-frame streamwise, crosswind, and vertical coordinates.  Returned
        tensors have shape ``[turbine, azimuth, radial]``.
        """

        solution = self.solve_wake_state(positions_m, yaw_rad, wind_state)
        return self.blade_point_fields_from_solution(
            solution, radial_positions_m, azimuth_rad
        )

    def blade_point_fields_from_solution(
        self,
        solution: dict[str, Tensor | dict[str, Tensor]],
        radial_positions_m: Tensor | Sequence[float],
        azimuth_rad: Tensor | Sequence[float],
        *,
        allow_rotor_center: bool = False,
    ) -> BladePointResult:
        """Sample a previously solved state, preserving position/yaw gradients."""
        yaw = solution["yaw_rad"]
        diameter = solution["diameter_m"]
        ambient_speed = solution["ambient_speed_mps"]
        ambient_ti = solution["ambient_turbulence_intensity"]
        wind_positions = solution["wind_frame_positions_m"]
        source_inflow = solution["source_inflow_mps"]
        source_crossflow = solution["source_crossflow_mps"]
        source_turbulence = solution["source_turbulence_intensity"]
        baseline_ct = solution["baseline_thrust_coefficient"]
        fields = solution["fields"]
        assert all(
            isinstance(value, Tensor)
            for value in (
                yaw,
                diameter,
                ambient_speed,
                ambient_ti,
                wind_positions,
                source_inflow,
                source_crossflow,
                source_turbulence,
                baseline_ct,
            )
        )
        assert isinstance(fields, dict)
        radial = _to_tensor(
            radial_positions_m,
            dtype=yaw.dtype,
            device=yaw.device,
        )
        azimuth = _to_tensor(
            azimuth_rad,
            dtype=yaw.dtype,
            device=yaw.device,
        )
        if radial.ndim != 1 or radial.numel() == 0:
            raise ValueError("radial_positions_m must be a non-empty vector.")
        if azimuth.ndim != 1 or azimuth.numel() == 0:
            raise ValueError("azimuth_rad must be a non-empty vector.")
        bad_radius = radial < 0.0 if allow_rotor_center else radial <= 0.0
        if bool(bad_radius.any().detach()) or bool(
            (radial.max() > 0.5 * diameter.min()).detach()
        ):
            raise ValueError("Blade radial positions must lie strictly inside every rotor.")

        radius = radial[None, None, :]
        azimuth_grid = azimuth[None, :, None]
        target_x_offset = -radius * torch.sin(yaw)[:, None, None] * torch.sin(
            azimuth_grid
        )
        target_y_offset = -radius * torch.cos(yaw)[:, None, None] * torch.sin(
            azimuth_grid
        )
        target_z_offset = radius * torch.cos(azimuth_grid)
        target_x = wind_positions[:, 0, None, None] + target_x_offset
        target_y = wind_positions[:, 1, None, None] + target_y_offset

        source_x = wind_positions[:, 0, None, None, None]
        source_y = wind_positions[:, 1, None, None, None]
        streamwise_m = target_x[None, :, :, :] - source_x
        crosswind_m = target_y[None, :, :, :] - source_y
        source_diameter = diameter[:, None, None, None]
        source_ct = baseline_ct[:, None, None, None]
        source_yaw = yaw[:, None, None, None]
        source_inflow_4d = source_inflow[:, None, None, None]
        source_crossflow_4d = source_crossflow[:, None, None, None]
        source_turbulence_4d = source_turbulence[:, None, None, None]
        source_tsr = (solution["source_tip_speed_ratio"][:, None, None, None]
                      if self.operating_schedule is not None else None)
        wake_turbulence = source_turbulence_4d
        positive_streamwise = smooth_positive_streamwise_distance(
            streamwise_m, source_diameter, self.numerical
        )
        terms = wake_terms(
            positive_streamwise,
            source_diameter,
            source_ct,
            source_yaw,
            source_inflow_4d,
            wake_turbulence,
            self.physical,
            source_tsr,
        )
        deflection = integrated_deflection_m(
            streamwise_m,
            source_diameter,
            source_ct,
            source_yaw,
            source_inflow_4d,
            source_crossflow_4d,
            wake_turbulence,
            self.physical,
            self.numerical,
            source_tsr,
        )
        relative_crosswind = crosswind_m - deflection
        gate = smooth_wake_gate(
            streamwise_m,
            relative_crosswind,
            terms.sigma_y_m,
            source_diameter,
            self.numerical,
        )
        relative_z = target_z_offset[None, :, :, :]
        gaussian = torch.exp(
            -(
                relative_crosswind.square()
                / (2.0 * terms.sigma_y_m.square())
                + relative_z.square() / (2.0 * terms.sigma_z_m.square())
            )
        )
        receiver_convection = fields["convection_speed_mps"][:, None, None]
        weighted_deficit = (
            gate * terms.convection_speed_mps * terms.deficit_mps * gaussian
        ).sum(dim=0) / receiver_convection.clamp_min(self.physical.minimum_radicand)
        point_ambient_speed = (
            power_law_speed(ambient_speed, target_z_offset, self.hub_height_m, self.physical.shear_exponent)
            if self.hub_height_m is not None else ambient_speed
        )
        mean_speed = (point_ambient_speed - weighted_deficit).clamp_min(
            self.physical.minimum_radicand
        )
        distance_diameters = (
            positive_streamwise / source_diameter
        ).clamp_min(self.numerical.smooth_distance_floor_diameters)
        added_ti_by_source = (
            self.physical.added_turbulence_coefficient
            * terms.axial_induction.pow(
                self.physical.added_turbulence_induction_exponent
            )
            * ambient_ti.pow(
                self.physical.added_turbulence_ambient_ti_exponent
            )
            * distance_diameters.pow(
                self.physical.added_turbulence_distance_exponent
            )
            * (source_inflow_4d / ambient_speed)
            * gaussian
            * gate
        )
        added_ti = self._aggregate_added_turbulence(
            added_ti_by_source,
            source_dimension=0,
        )
        return BladePointResult(
            mean_speed_mps=mean_speed,
            turbulence_intensity=torch.sqrt(ambient_ti.square() + added_ti.square()),
            radial_positions_m=radial,
            azimuth_rad=azimuth,
            rotor_effective_speed_mps=(fields["rotor_control_speed_mps"]
                                       if self.hub_height_m is not None else fields["effective_speed_mps"]),
            rotor_turbulence_intensity=fields["turbulence_intensity"],
        )

    def evaluate_wind_rose(
        self,
        positions_m: Tensor,
        yaw_rad_by_state: Tensor,
        wind_states: Sequence[WindState],
        *,
        diameters_m: Tensor | Sequence[float] | float | None = None,
        thrust_coefficients: Tensor | Sequence[float] | float | None = None,
    ) -> WindRoseResult:
        """Evaluate a wind rose and return electrical power and normalized AEP.

        yaw_rad_by_state must have shape [n_states, n_turbines]. Probabilities
        are normalised internally for the efficiency objective. Curve mode
        weights absolute MW by occurrence divided by expected isolated MW.
        Legacy mode retains occurrence-times-reference-power weighting.
        """

        if yaw_rad_by_state.ndim != 2:
            raise ValueError("yaw_rad_by_state must have shape [n_states, n_turbines].")
        if yaw_rad_by_state.shape[0] != len(wind_states):
            raise ValueError("One yaw row is required for every wind state.")

        solution = self._solve_wake_states(
            positions_m,
            yaw_rad_by_state,
            wind_states,
            diameters_m=diameters_m,
            thrust_coefficients=thrust_coefficients,
        )
        yaw = solution["yaw_rad"]
        fields = solution["fields"]
        wind_positions = solution["wind_frame_positions_m"]
        residual = solution["fixed_point_residual"]
        turbulence_residual = solution["turbulence_fixed_point_residual"]
        assert isinstance(yaw, Tensor)
        assert isinstance(fields, dict)
        assert isinstance(wind_positions, Tensor)
        assert isinstance(residual, Tensor)
        assert isinstance(turbulence_residual, Tensor)
        direct_yaw_factor = torch.cos(yaw).clamp_min(
            self.physical.minimum_radicand
        ).pow(self.physical.power_yaw_exponent)
        isolated_speed = (fields["isolated_power_equivalent_speed_mps"]
                          if self.hub_height_m is not None else solution["ambient_speed_mps"])
        legacy_fraction = (fields["evaluation_power_fraction"]
                           if self.hub_height_m is not None else fields["available_power_fraction"])
        power, power_fraction, valid = (curve_power(self.power_curve, fields["power_equivalent_speed_mps"], isolated_speed, direct_yaw_factor)
                                        if self.power_curve is not None else (None, legacy_fraction * direct_yaw_factor, None))
        state_power = power_fraction.mean(dim=-1)
        results = [
            FarmResult(
                power_fraction=power_fraction[index],
                turbine_power_mw=power[index] if power is not None else None,
                power_fraction_defined=valid[index] if valid is not None else None,
                power_equivalent_speed_mps=fields["power_equivalent_speed_mps"][index],
                available_power_fraction=fields["available_power_fraction"][index],
                effective_speed_mps=fields["effective_speed_mps"][index],
                transverse_speed_mps=fields["transverse_speed_mps"][index],
                turbulence_intensity=fields["turbulence_intensity"][index],
                wind_frame_positions_m=wind_positions[index],
                convection_speed_mps=fields["convection_speed_mps"][index],
                pairwise_gate=fields["gate"][index],
                fixed_point_residual=residual[index],
                turbulence_fixed_point_residual=turbulence_residual[index],
            )
            for index in range(len(wind_states))
        ]
        probabilities = torch.as_tensor(
            [state.probability for state in wind_states],
            dtype=positions_m.dtype,
            device=positions_m.device,
        )
        if bool((probabilities < 0.0).any().detach()) or bool(
            (probabilities.sum() <= 0.0).detach()
        ):
            raise ValueError("Wind-state probabilities must be non-negative and nonzero.")
        probabilities = probabilities / probabilities.sum()
        reference_power = torch.as_tensor(
            [state.energy_reference for state in wind_states],
            dtype=positions_m.dtype,
            device=positions_m.device,
        )
        if self.power_curve is not None:
            reference_power = (self.power_curve(isolated_speed).mean(dim=-1)
                               if self.hub_height_m is not None
                               else self.power_curve(solution["ambient_speed_mps"]))
        energy_weights = probabilities * reference_power
        denominator = energy_weights.sum()
        if self.power_curve is not None:
            energy_weights = probabilities / denominator.clamp_min(torch.finfo(probabilities.dtype).tiny)
            if not bool(denominator > 0):
                energy_weights = torch.zeros_like(probabilities)
        else:
            energy_weights = energy_weights / denominator
        return WindRoseResult(
            state_power_fraction=state_power,
            state_probabilities=probabilities,
            state_results=results,
            state_energy_weights=energy_weights,
            state_power_mw=power.mean(dim=-1) if power is not None else None,
        )

    def _evaluate_fields(
        self,
        streamwise_m: Tensor,
        crosswind_m: Tensor,
        diameter_m: Tensor,
        baseline_thrust_coefficient: Tensor,
        yaw_rad: Tensor,
        source_inflow_mps: Tensor,
        source_crossflow_mps: Tensor,
        source_turbulence_intensity: Tensor,
        ambient_speed_mps: Tensor,
        ambient_turbulence_intensity: Tensor,
        source_tip_speed_ratio: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if streamwise_m.ndim < 2 or streamwise_m.shape[-2] != streamwise_m.shape[-1]:
            raise ValueError(
                "streamwise_m must have shape [..., source, receiver] with "
                "equal source and receiver counts."
            )
        batch_shape = streamwise_m.shape[:-2]
        batch_dimensions = len(batch_shape)
        source_count = streamwise_m.shape[-2]
        expected_node_shape = batch_shape + (source_count,)
        if yaw_rad.shape != expected_node_shape:
            raise ValueError(f"yaw_rad must have shape {expected_node_shape}.")
        if source_turbulence_intensity.shape != expected_node_shape:
            raise ValueError(
                "source_turbulence_intensity must have shape "
                f"{expected_node_shape}."
            )
        shared_source_shape = (1,) * batch_dimensions + (source_count, 1)
        source_diameter = diameter_m.reshape(shared_source_shape)
        source_ct0 = (baseline_thrust_coefficient.reshape(shared_source_shape)
                      if baseline_thrust_coefficient.ndim == 1
                      else baseline_thrust_coefficient.unsqueeze(-1))
        source_yaw = yaw_rad.unsqueeze(-1)
        source_inflow = source_inflow_mps.unsqueeze(-1)
        source_crossflow = source_crossflow_mps.unsqueeze(-1)
        source_turbulence = source_turbulence_intensity.unsqueeze(-1)
        source_tsr = None if source_tip_speed_ratio is None else source_tip_speed_ratio.unsqueeze(-1)
        ambient_pair = ambient_speed_mps.reshape(batch_shape + (1, 1))
        ambient_ti_pair = ambient_turbulence_intensity.reshape(
            batch_shape + (1, 1)
        )
        ambient_receiver = ambient_speed_mps.reshape(batch_shape + (1,))
        ambient_ti_receiver = ambient_turbulence_intensity.reshape(
            batch_shape + (1,)
        )
        ambient_rotor = ambient_speed_mps.reshape(batch_shape + (1, 1, 1))
        source_dimension = batch_dimensions
        wake_turbulence = source_turbulence
        positive_streamwise = smooth_positive_streamwise_distance(
            streamwise_m,
            source_diameter,
            self.numerical,
        )
        terms = wake_terms(
            positive_streamwise,
            source_diameter,
            source_ct0,
            source_yaw,
            source_inflow,
            wake_turbulence,
            self.physical,
            source_tsr,
        )
        transverse_induction = transverse_induction_mps(
            streamwise_m,
            source_diameter,
            terms.thrust_coefficient,
            source_yaw,
            source_inflow,
            terms.sigma_y_m,
            terms.sigma_z_m,
            self.physical,
        )
        deflection = integrated_deflection_m(
            streamwise_m,
            source_diameter,
            source_ct0,
            source_yaw,
            source_inflow,
            source_crossflow,
            wake_turbulence,
            self.physical,
            self.numerical,
            source_tsr,
        )
        relative_crosswind = crosswind_m - deflection
        gate = smooth_wake_gate(
            streamwise_m,
            relative_crosswind,
            terms.sigma_y_m,
            source_diameter,
            self.numerical,
            source_dimension=source_dimension,
        )

        rotor_y_m, rotor_z_m, disk_mask = rotor_disk_quadrature(
            diameter_m,
            self.numerical.rotor_grid_points_per_axis,
        )
        rotor_shape = (1,) * (batch_dimensions + 1) + rotor_y_m.shape
        relative_crosswind_at_rotor = (
            crosswind_m[..., None, None]
            + rotor_y_m.reshape(rotor_shape)
            - deflection[..., None, None]
        )
        relative_z_at_rotor = rotor_z_m.reshape(rotor_shape)
        gaussian = torch.exp(
            -(
                relative_crosswind_at_rotor.square()
                / (2.0 * terms.sigma_y_m[..., None, None].square())
                + relative_z_at_rotor.square()
                / (2.0 * terms.sigma_z_m[..., None, None].square())
            )
        )
        convection_speed_mps = gaussian_mixture_convection_speed_mps(
            gate * terms.convection_speed_mps * terms.deficit_mps,
            deflection - crosswind_m,
            terms.sigma_y_m,
            terms.sigma_z_m,
            terms.convection_speed_mps,
            ambient_receiver,
            iterations=self.numerical.smooth_convection_iterations,
            minimum_radicand=self.physical.minimum_radicand,
            source_dimension=source_dimension,
        )
        weighted_deficit = (
            gate[..., None, None]
            * terms.convection_speed_mps[..., None, None]
            * terms.deficit_mps[..., None, None]
            * gaussian
        ).sum(dim=source_dimension) / convection_speed_mps[..., None, None].clamp_min(
            self.physical.minimum_radicand
        )
        rotor_speed = (
            ambient_rotor - weighted_deficit
        ).clamp_min(self.physical.minimum_radicand)
        mask = disk_mask.to(dtype=rotor_speed.dtype)
        available_power_fraction = (
            (rotor_speed / ambient_rotor).pow(3) * mask
        ).sum(dim=(-2, -1)) / mask.sum(dim=(-2, -1))
        effective_speed_mps = (rotor_speed * mask).sum(dim=(-2, -1)) / mask.sum(
            dim=(-2, -1)
        )

        centreline_gaussian = torch.exp(
            -relative_crosswind.square() / (2.0 * terms.sigma_y_m.square())
        )
        transverse_speed = (
            gate
            * transverse_induction
            * centreline_gaussian
        ).sum(dim=source_dimension)

        distance_diameters = (
            positive_streamwise / source_diameter
        ).clamp_min(self.numerical.smooth_distance_floor_diameters)
        added_ti_by_source = (
            self.physical.added_turbulence_coefficient
            * terms.axial_induction.pow(
                self.physical.added_turbulence_induction_exponent
            )
            * ambient_ti_pair.pow(
                self.physical.added_turbulence_ambient_ti_exponent
            )
            * distance_diameters.pow(
                self.physical.added_turbulence_distance_exponent
            )
            * (source_inflow / ambient_pair)
            * centreline_gaussian
            * gate
        )
        smooth_added_ti = self._aggregate_added_turbulence(
            added_ti_by_source,
            source_dimension=source_dimension,
        )
        turbulence_intensity = torch.sqrt(
            ambient_ti_receiver.square() + smooth_added_ti.square()
        )
        result = {
            "available_power_fraction": available_power_fraction,
            "power_equivalent_speed_mps": power_equivalent_speed(rotor_speed, mask),
            "effective_speed_mps": effective_speed_mps,
            "transverse_speed_mps": transverse_speed,
            "turbulence_intensity": turbulence_intensity,
            "convection_speed_mps": convection_speed_mps,
            "gate": gate,
        }
        if self.hub_height_m is not None:
            rotor_height_offset = rotor_z_m.reshape((1,) * batch_dimensions + rotor_z_m.shape)
            sheared_ambient = power_law_speed(
                ambient_rotor, rotor_height_offset, self.hub_height_m,
                self.physical.shear_exponent,
            )
            sheared_rotor_speed = (sheared_ambient - weighted_deficit).clamp_min(
                self.physical.minimum_radicand
            )
            isolated_power = power_equivalent_speed(sheared_ambient, mask)
            result["power_equivalent_speed_mps"] = power_equivalent_speed(
                sheared_rotor_speed, mask
            )
            result["isolated_power_equivalent_speed_mps"] = isolated_power
            result["evaluation_power_fraction"] = (
                result["power_equivalent_speed_mps"] / isolated_power
            ).pow(3)
            result["rotor_control_speed_mps"] = (
                sheared_rotor_speed * mask
            ).sum(dim=(-2, -1)) / mask.sum(dim=(-2, -1))
        return result

    def _validate_sheared_rotor_clearance(self, diameter_m: Tensor) -> None:
        if self.hub_height_m is not None and bool(
            (diameter_m >= 2.0 * self.hub_height_m).any().detach()
        ):
            raise ValueError("Sheared rotor must remain strictly above ground.")
