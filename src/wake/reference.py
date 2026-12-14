"""MATLAB-compatible ordered reference implementation.

This module keeps the supplied algorithm's directional ordering, hard wake
membership, dynamic grids, and early-stop logic. It is for equation-level
comparison with MATLAB, not for robust location optimisation. Use
``DifferentiableFarmModel`` for layout gradients.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor

from difco.core.config import NumericalParameters, PhysicalParameters
from difco.core.types import FarmResult, WindState
from difco.geometry.wind_frame import rotate_to_wind_frame

from .deflection import (
    linear_interpolate,
    reference_deflection_m,
    transverse_induction_mps,
)
from .expansion import wake_terms
from .inflow import power_law_speed, turbine_hub_height_m
from .thrust import ThrustCurve
from .power import PowerCurve, curve_power


@dataclass
class _WakeTrajectory:
    """Wake fields emitted by one ordered source turbine."""

    source_x_m: Tensor
    source_y_m: Tensor
    inflow_speed_mps: Tensor
    axial_induction: Tensor
    diameter_m: Tensor
    baseline_thrust_coefficient: Tensor
    yaw_rad: Tensor
    x_m: Tensor
    centre_y_m: Tensor
    sigma_y_m: Tensor
    sigma_z_m: Tensor
    deficit_mps: Tensor
    convection_speed_mps: Tensor
    transverse_induction_mps: Tensor


@dataclass
class _Inflow:
    """Local target-turbine quantities returned by wake combination."""

    available_power_fraction: Tensor
    effective_speed_mps: Tensor
    transverse_speed_mps: Tensor
    turbulence_intensity: Tensor
    convection_speed_mps: Tensor
    power_equivalent_speed_mps: Tensor | None = None
    isolated_power_equivalent_speed_mps: Tensor | None = None


def _to_tensor(
    value: Tensor | Sequence[float] | float,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    if isinstance(value, Tensor):
        return value.to(dtype=dtype, device=device)
    return torch.as_tensor(value, dtype=dtype, device=device)


def _broadcast_turbine_parameter(
    value: Tensor | Sequence[float] | float | None,
    count: int,
    default: float,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    raw = _to_tensor(default if value is None else value, dtype=dtype, device=device)
    if raw.ndim == 0:
        return raw.expand(count)
    if raw.shape != (count,):
        raise ValueError(f"Turbine parameter must have shape [{count}].")
    return raw


class ReferenceFarmPowerModel:
    """Evaluate the supplied Novel wake-combination formulation.

    The model accepts positions in map coordinates and internally rotates them
    to the MATLAB wind frame. Results are returned in the original input order.
    Sorting is intentionally retained only for MATLAB equivalence.
    """

    def __init__(
        self,
        physical: PhysicalParameters | None = None,
        numerical: NumericalParameters | None = None,
        *,
        preserve_matlab_transverse_overwrite: bool = True,
    ) -> None:
        self.physical = physical or PhysicalParameters()
        self.numerical = numerical or NumericalParameters()
        self.hub_height_m = (
            turbine_hub_height_m(self.physical.thrust_curve_yaml)
            if self.physical.inflow_profile == "power_law" else None
        )
        self.power_curve = PowerCurve(self.physical.thrust_curve_yaml) if self.physical.power_mode == "turbine_curve" else None
        if self.physical.thrust_coefficient_mode not in {"constant", "turbine_curve"}:
            raise ValueError("thrust_coefficient_mode must be 'constant' or 'turbine_curve'.")
        self.thrust_curve = (ThrustCurve(self.physical.thrust_curve_yaml)
                             if self.physical.thrust_coefficient_mode == "turbine_curve" else None)
        self.preserve_matlab_transverse_overwrite = (
            preserve_matlab_transverse_overwrite
        )
        if self.physical.tip_speed_ratio_mode != "fixed":
            raise ValueError("Scheduled TSR requires DifferentiableFarmModel; the MATLAB reference uses fixed TSR.")

    def evaluate(
        self,
        positions_m: Tensor,
        yaw_rad: Tensor,
        wind_state: WindState,
        *,
        diameters_m: Tensor | Sequence[float] | float | None = None,
        thrust_coefficients: Tensor | Sequence[float] | float | None = None,
    ) -> FarmResult:
        """Evaluate one wind state with MATLAB-style ordered propagation."""

        if positions_m.ndim != 2 or positions_m.shape[-1] != 2:
            raise ValueError("positions_m must have shape [n_turbines, 2].")
        if not positions_m.is_floating_point():
            positions_m = positions_m.to(torch.float64)

        dtype = positions_m.dtype
        device = positions_m.device
        turbine_count = positions_m.shape[0]
        yaw = _to_tensor(yaw_rad, dtype=dtype, device=device)
        if yaw.shape != (turbine_count,):
            raise ValueError(f"yaw_rad must have shape [{turbine_count}].")

        diameter = _broadcast_turbine_parameter(
            diameters_m,
            turbine_count,
            self.physical.rotor_diameter_m,
            dtype=dtype,
            device=device,
        )
        if self.hub_height_m is not None and bool(
            (diameter >= 2.0 * self.hub_height_m).any().detach()
        ):
            raise ValueError("Sheared rotor must remain strictly above ground.")
        ct0 = _broadcast_turbine_parameter(
            thrust_coefficients,
            turbine_count,
            self.physical.baseline_thrust_coefficient,
            dtype=dtype,
            device=device,
        )
        wind_positions = rotate_to_wind_frame(
            positions_m,
            wind_state.direction_from_deg,
        )
        order = torch.argsort(wind_positions[:, 0], stable=True)
        inverse_order = torch.empty_like(order)
        inverse_order[order] = torch.arange(turbine_count, device=device)

        ordered_positions = wind_positions.index_select(0, order)
        ordered_yaw = yaw.index_select(0, order)
        ordered_diameter = diameter.index_select(0, order)
        ordered_ct0 = ct0.index_select(0, order)
        result = self._evaluate_ordered(
            ordered_positions,
            ordered_yaw,
            ordered_diameter,
            ordered_ct0,
            wind_state,
            use_curve=thrust_coefficients is None and self.thrust_curve is not None,
        )

        return FarmResult(
            power_fraction=result.power_fraction.index_select(0, inverse_order),
            turbine_power_mw=result.turbine_power_mw.index_select(0, inverse_order) if result.turbine_power_mw is not None else None,
            power_equivalent_speed_mps=result.power_equivalent_speed_mps.index_select(0, inverse_order),
            power_fraction_defined=result.power_fraction_defined.index_select(0, inverse_order) if result.power_fraction_defined is not None else None,
            available_power_fraction=result.available_power_fraction.index_select(
                0,
                inverse_order,
            ),
            effective_speed_mps=result.effective_speed_mps.index_select(
                0,
                inverse_order,
            ),
            transverse_speed_mps=result.transverse_speed_mps.index_select(
                0,
                inverse_order,
            ),
            turbulence_intensity=result.turbulence_intensity.index_select(
                0,
                inverse_order,
            ),
            wind_frame_positions_m=wind_positions,
            convection_speed_mps=result.convection_speed_mps.index_select(
                0,
                inverse_order,
            ),
        )

    def _evaluate_ordered(
        self,
        positions_m: Tensor,
        yaw_rad: Tensor,
        diameters_m: Tensor,
        thrust_coefficients: Tensor,
        wind_state: WindState,
        *,
        use_curve: bool,
    ) -> FarmResult:
        dtype = positions_m.dtype
        device = positions_m.device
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
        maximum_x = positions_m[:, 0].max()
        sources: list[_WakeTrajectory] = []
        inflows: list[_Inflow] = []

        for index in range(positions_m.shape[0]):
            target_x = positions_m[index, 0]
            target_y = positions_m[index, 1]
            inflow = self._combine_novel(
                sources,
                target_x,
                target_y,
                diameters_m[index],
                ambient_speed,
                ambient_ti,
            )
            source = self._build_trajectory(
                source_x_m=target_x,
                source_y_m=target_y,
                diameter_m=diameters_m[index],
                baseline_thrust_coefficient=(self.thrust_curve(inflow.effective_speed_mps)
                    if use_curve and self.thrust_curve is not None else thrust_coefficients[index]),
                yaw_rad=yaw_rad[index],
                inflow_speed_mps=inflow.effective_speed_mps,
                crossflow_speed_mps=inflow.transverse_speed_mps,
                turbulence_intensity=inflow.turbulence_intensity,
                maximum_x_m=maximum_x,
                upstream_sources=sources,
            )
            inflows.append(inflow)
            sources.append(source)

        fap = torch.stack([inflow.available_power_fraction for inflow in inflows])
        effective_speed = torch.stack([inflow.effective_speed_mps for inflow in inflows])
        transverse_speed = torch.stack(
            [inflow.transverse_speed_mps for inflow in inflows]
        )
        turbulence = torch.stack(
            [inflow.turbulence_intensity for inflow in inflows]
        )
        convection_speed = torch.stack(
            [inflow.convection_speed_mps for inflow in inflows]
        )
        yaw_factor = torch.cos(yaw_rad).clamp_min(
            self.physical.minimum_radicand
        ).pow(self.physical.power_yaw_exponent)
        if self.hub_height_m is None:
            equivalent = ambient_speed * fap.clamp_min(0).pow(1.0 / 3.0)
            isolated = ambient_speed
            legacy_fraction = fap
        else:
            if any(inflow.power_equivalent_speed_mps is None or
                   inflow.isolated_power_equivalent_speed_mps is None
                   for inflow in inflows):
                raise RuntimeError("Sheared reference inflow is missing rotor power speeds.")
            equivalent = torch.stack([inflow.power_equivalent_speed_mps for inflow in inflows])
            isolated = torch.stack([inflow.isolated_power_equivalent_speed_mps for inflow in inflows])
            legacy_fraction = (equivalent / isolated).pow(3)
        power, fraction, valid = (curve_power(self.power_curve, equivalent, isolated, yaw_factor)
                                  if self.power_curve is not None else (None, legacy_fraction * yaw_factor, None))
        return FarmResult(
            power_fraction=fraction,
            turbine_power_mw=power,
            power_equivalent_speed_mps=equivalent,
            power_fraction_defined=valid,
            available_power_fraction=fap,
            effective_speed_mps=effective_speed,
            transverse_speed_mps=transverse_speed,
            turbulence_intensity=turbulence,
            wind_frame_positions_m=positions_m,
            convection_speed_mps=convection_speed,
        )

    def _build_trajectory(
        self,
        *,
        source_x_m: Tensor,
        source_y_m: Tensor,
        diameter_m: Tensor,
        baseline_thrust_coefficient: Tensor,
        yaw_rad: Tensor,
        inflow_speed_mps: Tensor,
        crossflow_speed_mps: Tensor,
        turbulence_intensity: Tensor,
        maximum_x_m: Tensor,
        upstream_sources: list[_WakeTrajectory],
    ) -> _WakeTrajectory:
        step = self.numerical.reference_axial_step_diameters * diameter_m
        extent = maximum_x_m - source_x_m + 5.0 * diameter_m
        point_count = int(torch.ceil((extent / step).detach()).item()) + 1
        relative_x = torch.arange(
            point_count,
            dtype=diameter_m.dtype,
            device=diameter_m.device,
        ) * step
        terms = wake_terms(
            relative_x,
            diameter_m,
            baseline_thrust_coefficient,
            yaw_rad,
            inflow_speed_mps,
            turbulence_intensity,
            self.physical,
        )
        transverse_induction = transverse_induction_mps(
            relative_x,
            diameter_m,
            terms.thrust_coefficient,
            yaw_rad,
            inflow_speed_mps,
            terms.sigma_y_m,
            terms.sigma_z_m,
            self.physical,
        )
        centreline_offset = reference_deflection_m(
            relative_x,
            terms,
            transverse_induction,
            source_x_m,
            source_y_m,
            diameter_m,
            yaw_rad,
            inflow_speed_mps,
            crossflow_speed_mps,
            upstream_sources,
            self.physical,
            self.numerical,
        )
        return _WakeTrajectory(
            source_x_m=source_x_m,
            source_y_m=source_y_m,
            inflow_speed_mps=inflow_speed_mps,
            axial_induction=terms.axial_induction,
            diameter_m=diameter_m,
            baseline_thrust_coefficient=baseline_thrust_coefficient,
            yaw_rad=yaw_rad,
            x_m=relative_x + source_x_m,
            centre_y_m=centreline_offset + source_y_m,
            sigma_y_m=terms.sigma_y_m,
            sigma_z_m=terms.sigma_z_m,
            deficit_mps=terms.deficit_mps,
            convection_speed_mps=terms.convection_speed_mps,
            transverse_induction_mps=transverse_induction,
        )

    def _combine_novel(
        self,
        sources: list[_WakeTrajectory],
        target_x_m: Tensor,
        target_y_m: Tensor,
        target_diameter_m: Tensor,
        ambient_speed_mps: Tensor,
        ambient_turbulence_intensity: Tensor,
    ) -> _Inflow:
        selected: list[tuple[_WakeTrajectory, Tensor, Tensor, Tensor, Tensor, Tensor]] = []
        for source in sources:
            if not bool((source.source_x_m < target_x_m).detach()):
                continue
            sigma_y = linear_interpolate(source.x_m, source.sigma_y_m, target_x_m)
            centre_y = linear_interpolate(source.x_m, source.centre_y_m, target_x_m)
            if not bool(torch.isfinite(sigma_y * centre_y).detach()):
                continue
            in_wake = (target_y_m - centre_y).abs() < (
                self.numerical.smooth_wake_cutoff_sigma * sigma_y
            )
            if not bool(in_wake.detach()):
                continue
            convection = linear_interpolate(
                source.x_m,
                source.convection_speed_mps,
                target_x_m,
            )
            deficit = linear_interpolate(
                source.x_m,
                source.deficit_mps,
                target_x_m,
            )
            transverse = linear_interpolate(
                source.x_m,
                source.transverse_induction_mps,
                target_x_m,
            )
            sigma_z = linear_interpolate(source.x_m, source.sigma_z_m, target_x_m)
            selected.append(
                (
                    source,
                    convection,
                    deficit,
                    transverse,
                    sigma_y,
                    sigma_z,
                )
            )

        if not selected:
            isolated = (
                self._isolated_rotor_power_speed(ambient_speed_mps, target_diameter_m)
                if self.hub_height_m is not None else None
            )
            return _Inflow(
                available_power_fraction=torch.ones_like(ambient_speed_mps),
                effective_speed_mps=ambient_speed_mps,
                transverse_speed_mps=torch.zeros_like(ambient_speed_mps),
                turbulence_intensity=ambient_turbulence_intensity,
                convection_speed_mps=ambient_speed_mps,
                power_equivalent_speed_mps=isolated,
                isolated_power_equivalent_speed_mps=isolated,
            )

        source_x = torch.stack([item[0].source_x_m for item in selected])
        source_y = torch.stack([item[0].source_y_m for item in selected])
        source_u0 = torch.stack([item[0].inflow_speed_mps for item in selected])
        source_a = torch.stack([item[0].axial_induction for item in selected])
        source_d = torch.stack([item[0].diameter_m for item in selected])
        convection = torch.stack([item[1] for item in selected])
        deficit = torch.stack([item[2] for item in selected])
        transverse = torch.stack([item[3] for item in selected])
        sigma_y = torch.stack([item[4] for item in selected])
        sigma_z = torch.stack([item[5] for item in selected])
        centre_y = torch.stack(
            [
                linear_interpolate(item[0].x_m, item[0].centre_y_m, target_x_m)
                for item in selected
            ]
        )

        y_min = (centre_y - self.numerical.smooth_wake_cutoff_sigma * sigma_y).min()
        y_max = (centre_y + self.numerical.smooth_wake_cutoff_sigma * sigma_y).max()
        z_min = (-self.numerical.smooth_wake_cutoff_sigma * sigma_z).min()
        z_max = (self.numerical.smooth_wake_cutoff_sigma * sigma_z).max()
        spacing = torch.maximum(
            target_diameter_m / 10.0,
            (y_max - y_min) / 100.0,
        )
        y_count = int(torch.floor(((y_max - y_min) / spacing).detach()).item()) + 1
        z_count = int(torch.floor(((z_max - z_min) / spacing).detach()).item()) + 1
        y_nodes = y_min + torch.arange(
            y_count,
            dtype=target_diameter_m.dtype,
            device=target_diameter_m.device,
        ) * spacing
        z_nodes = z_min + torch.arange(
            z_count,
            dtype=target_diameter_m.dtype,
            device=target_diameter_m.device,
        ) * spacing
        y_grid, z_grid = torch.meshgrid(y_nodes, z_nodes, indexing="ij")
        source_gaussian = torch.exp(
            -(
                (y_grid.unsqueeze(0) - centre_y[:, None, None]).square()
                / (2.0 * sigma_y[:, None, None].square())
                + z_grid.unsqueeze(0).square()
                / (2.0 * sigma_z[:, None, None].square())
            )
        )
        convection_deficit = (
            convection[:, None, None]
            * deficit[:, None, None]
            * source_gaussian
        ).sum(dim=0)
        global_convection = convection.max()
        for _ in range(self.numerical.reference_convection_iterations):
            total_deficit = convection_deficit / global_convection.clamp_min(
                self.physical.minimum_radicand
            )
            local_speed = ambient_speed_mps - total_deficit
            updated_convection = (
                total_deficit * local_speed
            ).sum() / total_deficit.sum().clamp_min(self.physical.minimum_radicand)
            difference = (updated_convection - global_convection).abs()
            if float(difference.detach()) < 0.01:
                break
            global_convection = updated_convection

        rotor_y = torch.linspace(
            -0.5 * target_diameter_m,
            0.5 * target_diameter_m,
            self.numerical.rotor_grid_points_per_axis,
            dtype=target_diameter_m.dtype,
            device=target_diameter_m.device,
        )
        rotor_z = rotor_y
        rotor_y_grid, rotor_z_grid = torch.meshgrid(rotor_y, rotor_z, indexing="ij")
        disk_mask = (
            rotor_y_grid.square() + rotor_z_grid.square()
        ) <= (0.5 * target_diameter_m).square()
        rotor_gaussian = torch.exp(
            -(
                (rotor_y_grid.unsqueeze(0) + target_y_m - centre_y[:, None, None]).square()
                / (2.0 * sigma_y[:, None, None].square())
                + rotor_z_grid.unsqueeze(0).square()
                / (2.0 * sigma_z[:, None, None].square())
            )
        )
        rotor_deficit = (
            convection[:, None, None]
            * deficit[:, None, None]
            * rotor_gaussian
        ).sum(dim=0) / global_convection.clamp_min(self.physical.minimum_radicand)
        rotor_speed = ambient_speed_mps - rotor_deficit
        effective_speed = rotor_speed[disk_mask].mean()
        available_power = (
            rotor_speed[disk_mask].pow(3).mean() / ambient_speed_mps.pow(3)
        )
        if self.hub_height_m is not None:
            sheared_ambient = power_law_speed(
                ambient_speed_mps, rotor_z_grid, self.hub_height_m,
                self.physical.shear_exponent,
            )
            sheared_rotor_speed = (sheared_ambient - rotor_deficit).clamp_min(
                self.physical.minimum_radicand
            )
            isolated_power_speed = sheared_ambient[disk_mask].pow(3).mean().pow(1.0 / 3.0)
            power_speed = sheared_rotor_speed[disk_mask].pow(3).mean().pow(1.0 / 3.0)
        else:
            isolated_power_speed = None
            power_speed = None

        added_ti = (
            self.physical.added_turbulence_coefficient
            * source_a.pow(self.physical.added_turbulence_induction_exponent)
            * ambient_turbulence_intensity.pow(
                self.physical.added_turbulence_ambient_ti_exponent
            )
            * ((target_x_m - source_x) / source_d).pow(
                self.physical.added_turbulence_distance_exponent
            )
            * (source_u0 / ambient_speed_mps)
            * torch.exp(
                -(target_y_m - centre_y).square() / (2.0 * sigma_y.square())
            )
        )
        local_turbulence = torch.sqrt(
            ambient_turbulence_intensity.square() + added_ti.max().square()
        )

        transverse_field = torch.zeros_like(rotor_y_grid)
        for index in range(len(selected)):
            contribution = (
                source_u0[index]
                * transverse[index]
                * rotor_gaussian[index]
            )
            if self.preserve_matlab_transverse_overwrite:
                transverse_field = contribution
            else:
                transverse_field = transverse_field + contribution
        local_crossflow = transverse_field[disk_mask].mean() / effective_speed.clamp_min(
            self.physical.minimum_radicand
        )
        return _Inflow(
            available_power_fraction=available_power,
            effective_speed_mps=effective_speed,
            transverse_speed_mps=local_crossflow,
            turbulence_intensity=local_turbulence,
            convection_speed_mps=global_convection,
            power_equivalent_speed_mps=power_speed,
            isolated_power_equivalent_speed_mps=isolated_power_speed,
        )

    def _isolated_rotor_power_speed(
        self, ambient_speed_mps: Tensor, diameter_m: Tensor
    ) -> Tensor:
        """Cube-mean sheared speed on the reference model's Cartesian disk."""
        assert self.hub_height_m is not None
        nodes = torch.linspace(
            -0.5 * diameter_m, 0.5 * diameter_m,
            self.numerical.rotor_grid_points_per_axis,
            dtype=diameter_m.dtype, device=diameter_m.device,
        )
        y_grid, z_grid = torch.meshgrid(nodes, nodes, indexing="ij")
        disk_mask = y_grid.square() + z_grid.square() <= (0.5 * diameter_m).square()
        speeds = power_law_speed(
            ambient_speed_mps, z_grid, self.hub_height_m,
            self.physical.shear_exponent,
        )
        return speeds[disk_mask].pow(3).mean().pow(1.0 / 3.0)
