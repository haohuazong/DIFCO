"""Float64 PyTorch blade-element/momentum aerodynamics with implicit gradients.

The implementation follows the one-dimensional inflow-angle formulation used
by CCBlade.  Bracketing and bisection are deliberately detached; gradients of
the converged root are restored with the implicit-function theorem.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.interpolate import PPoly, UnivariateSpline
from torch import Tensor

from .data import PolarTable, V80AerodynamicData
from .types import BEMResult


@dataclass(frozen=True)
class _PolarSpline:
    reynolds: float
    alpha_rad: tuple[float, ...]
    cl_coefficients: tuple[tuple[float, ...], ...]
    cd_coefficients: tuple[tuple[float, ...], ...]

    @classmethod
    def from_table(cls, table: PolarTable) -> "_PolarSpline":
        alpha = np.deg2rad(np.asarray(table.alpha_deg, dtype=float))
        # CCBlade duplicates a single-Re table before fitting RectBivariateSpline.
        # The equivalent one-dimensional smoothing budgets are half its 0.01
        # (Cl) and 0.001 (Cd) values because the data are present twice.
        cl_spline = UnivariateSpline(alpha, np.asarray(table.cl), k=3, s=0.005)
        cd_spline = UnivariateSpline(alpha, np.asarray(table.cd), k=3, s=0.0005)
        cl_piecewise = PPoly.from_spline(cl_spline._eval_args)
        cd_piecewise = PPoly.from_spline(cd_spline._eval_args)
        # Smoothing generally selects different Cl/Cd knots, so each set
        # carries its own breakpoints in the first tuple below.
        return cls(
            reynolds=table.reynolds,
            alpha_rad=tuple(alpha.tolist()),
            cl_coefficients=(
                tuple(cl_piecewise.x.tolist()),
                *tuple(tuple(row.tolist()) for row in cl_piecewise.c),
            ),
            cd_coefficients=(
                tuple(cd_piecewise.x.tolist()),
                *tuple(tuple(row.tolist()) for row in cd_piecewise.c),
            ),
        )


def _piecewise_cubic_evaluate(
    query: Tensor,
    domain_values: tuple[float, ...],
    coefficients_values: tuple[tuple[float, ...], ...],
    *,
    clamp_for_root_search: bool,
) -> Tensor:
    domain = torch.as_tensor(domain_values, dtype=query.dtype, device=query.device)
    piecewise_knots = torch.as_tensor(
        coefficients_values[0], dtype=query.dtype, device=query.device
    )
    evaluation_query = query.clamp(domain[0], domain[-1]) if clamp_for_root_search else query
    interval = torch.searchsorted(piecewise_knots, evaluation_query.contiguous(), right=True) - 1
    interval = interval.clamp(0, piecewise_knots.numel() - 2)
    dx = evaluation_query - piecewise_knots[interval]
    coefficients = torch.as_tensor(
        coefficients_values[1:], dtype=query.dtype, device=query.device
    )
    return (
        (coefficients[0, interval] * dx + coefficients[1, interval]) * dx
        + coefficients[2, interval]
    ) * dx + coefficients[3, interval]


class DifferentiableBEM:
    """CCBlade-consistent aerodynamic layer for fixed V80 geometry."""

    def __init__(
        self,
        data: V80AerodynamicData,
        *,
        root_tolerance: float = 1.0e-10,
        max_iterations: int = 60,
        generator_efficiency: float = 0.944,
        polar_out_of_range_policy: str = "error",
    ) -> None:
        if root_tolerance <= 0.0 or max_iterations < 1:
            raise ValueError("BEM root settings must be positive.")
        if not 0.0 < generator_efficiency <= 1.0:
            raise ValueError("generator_efficiency must lie in (0, 1].")
        if polar_out_of_range_policy not in {
            "error", "endpoint_hold_within_2deg", "endpoint_hold_within_3deg",
            "spline_continuation_within_2deg"
        }:
            raise ValueError("Unsupported polar_out_of_range_policy.")
        self.data = data
        self.root_tolerance = root_tolerance
        self.max_iterations = max_iterations
        self.generator_efficiency = generator_efficiency
        self.polar_out_of_range_policy = polar_out_of_range_policy
        families = data.airfoil_by_name
        self._station_polars = tuple(
            tuple(_PolarSpline.from_table(table) for table in families[name].tables)
            for name in data.airfoil_names
        )

    def _polar_values(
        self,
        alpha_rad: Tensor,
        reynolds: Tensor,
        *,
        clamp_for_root_search: bool,
    ) -> tuple[Tensor, Tensor]:
        """Interpolate Cl/Cd by angle and, when supplied, log Reynolds number."""

        cl_by_station: list[Tensor] = []
        cd_by_station: list[Tensor] = []
        for radial_index, splines in enumerate(self._station_polars):
            alpha = alpha_rad[:, :, radial_index, :]
            re = reynolds[:, :, radial_index, :]
            cl_tables = [
                _piecewise_cubic_evaluate(
                    alpha,
                    spline.alpha_rad,
                    spline.cl_coefficients,
                    clamp_for_root_search=(clamp_for_root_search or self.polar_out_of_range_policy.startswith("endpoint_hold_within_")),
                )
                for spline in splines
            ]
            cd_tables = [
                _piecewise_cubic_evaluate(
                    alpha,
                    spline.alpha_rad,
                    spline.cd_coefficients,
                    clamp_for_root_search=(clamp_for_root_search or self.polar_out_of_range_policy.startswith("endpoint_hold_within_")),
                )
                for spline in splines
            ]
            if len(splines) == 1:
                cl_by_station.append(cl_tables[0])
                cd_by_station.append(cd_tables[0])
                continue
            log_reynolds = torch.log(re.clamp_min(torch.finfo(re.dtype).tiny))
            table_re = torch.as_tensor(
                [math.log(spline.reynolds) for spline in splines],
                dtype=re.dtype,
                device=re.device,
            )
            upper = torch.searchsorted(table_re, log_reynolds, right=True).clamp(
                1, len(splines) - 1
            )
            lower = upper - 1
            weight = (
                (log_reynolds - table_re[lower])
                / (table_re[upper] - table_re[lower])
            ).clamp(0.0, 1.0)
            cl_stack = torch.stack(cl_tables, dim=-1)
            cd_stack = torch.stack(cd_tables, dim=-1)
            cl_by_station.append(
                torch.gather(cl_stack, -1, lower[..., None])[..., 0] * (1.0 - weight)
                + torch.gather(cl_stack, -1, upper[..., None])[..., 0] * weight
            )
            cd_by_station.append(
                torch.gather(cd_stack, -1, lower[..., None])[..., 0] * (1.0 - weight)
                + torch.gather(cd_stack, -1, upper[..., None])[..., 0] * weight
            )
        return torch.stack(cl_by_station, dim=2), torch.stack(cd_by_station, dim=2)

    def _induction_residual(
        self,
        phi: Tensor,
        axial_speed_mps: Tensor,
        tangential_speed_mps: Tensor,
        pitch_rad: Tensor,
        *,
        clamp_for_root_search: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        radial = torch.as_tensor(
            self.data.radial_positions_m, dtype=phi.dtype, device=phi.device
        )[None, None, :, None]
        chord = torch.as_tensor(self.data.chord_m, dtype=phi.dtype, device=phi.device)[
            None, None, :, None
        ]
        twist = torch.deg2rad(
            torch.as_tensor(self.data.twist_deg, dtype=phi.dtype, device=phi.device)
        )[None, None, :, None]
        alpha = phi - (twist + pitch_rad[:, None, None, None])
        uninduced_relative_speed = torch.sqrt(
            axial_speed_mps.square() + tangential_speed_mps.square()
        )
        reynolds = (
            self.data.air_density_kg_per_m3
            * uninduced_relative_speed
            * chord
            / self.data.dynamic_viscosity_kg_per_m_s
        )
        cl, cd = self._polar_values(
            alpha, reynolds, clamp_for_root_search=clamp_for_root_search
        )
        sin_phi = torch.sin(phi)
        cos_phi = torch.cos(phi)
        cn = cl * cos_phi + cd * sin_phi
        ct = cl * sin_phi - cd * cos_phi
        sin_magnitude = sin_phi.abs().clamp_min(1.0e-12)
        blade_factor = 0.5 * self.data.blade_count
        tip_exponent = -blade_factor * (self.data.tip_radius_m - radial) / (
            radial * sin_magnitude
        )
        hub_exponent = -blade_factor * (radial - self.data.hub_radius_m) / (
            self.data.hub_radius_m * sin_magnitude
        )
        tip_loss = (2.0 / math.pi) * torch.acos(torch.exp(tip_exponent).clamp(0.0, 1.0))
        hub_loss = (2.0 / math.pi) * torch.acos(torch.exp(hub_exponent).clamp(0.0, 1.0))
        loss = (tip_loss * hub_loss).clamp_min(1.0e-6)
        solidity = self.data.blade_count * chord / (2.0 * math.pi * radial)
        k = solidity * cn / (4.0 * loss * sin_phi.square().clamp_min(1.0e-12))
        momentum_a = k / (1.0 + k)
        gamma1 = 2.0 * loss * k - (10.0 / 9.0 - loss)
        gamma2 = 2.0 * loss * k - loss * (4.0 / 3.0 - loss)
        gamma3 = 2.0 * loss * k - (25.0 / 9.0 - 2.0 * loss)
        buhl_a = (gamma1 - torch.sqrt(gamma2.clamp_min(0.0))) / gamma3
        axial_induction = torch.where(k <= 2.0 / 3.0, momentum_a, buhl_a)
        kp = solidity * ct / (
            4.0 * loss * sin_phi * cos_phi + torch.sign(sin_phi * cos_phi) * 1.0e-12
        )
        tangential_induction = kp / (1.0 - kp)
        # At inner blade stations, yawed above-rated inflow can reverse Vy.
        # Preserve its sign as in CCBlade's lambda_r=Vy/Vx formulation; a
        # positive-only clamp creates a spurious near-pi/2 solution and enormous
        # induced velocities even though every intermediate value is finite.
        safe_tangential_speed = torch.where(
            tangential_speed_mps.abs() >= 1.0e-12,
            tangential_speed_mps,
            torch.where(tangential_speed_mps < 0.0, -1.0e-12, 1.0e-12),
        )
        residual = sin_phi / (1.0 - axial_induction) - (
            axial_speed_mps / safe_tangential_speed
        ) * cos_phi / (1.0 + tangential_induction)
        return residual, axial_induction, tangential_induction, cl, cd

    def _root_failure(self, mask: Tensor, reason: str) -> RuntimeError:
        indices = torch.nonzero(mask.detach(), as_tuple=False)
        examples = [tuple(int(value) for value in row) for row in indices[:8].cpu().tolist()]
        return RuntimeError(
            f"BEM {reason} at {indices.shape[0]} states; "
            f"example (turbine, azimuth, radial, sample) indices: {examples}."
        )

    def _solve_phi(
        self,
        axial_speed_mps: Tensor,
        tangential_speed_mps: Tensor,
        pitch_rad: Tensor,
    ) -> Tensor:
        shape = axial_speed_mps.shape
        epsilon = 1.0e-6
        with torch.no_grad():
            def detached_residual(candidate: Tensor) -> Tensor:
                return self._induction_residual(
                    candidate,
                    axial_speed_mps.detach(),
                    tangential_speed_mps.detach(),
                    pitch_rad.detach(),
                    clamp_for_root_search=True,
                )[0]

            positive_low = torch.full(
                shape,
                epsilon,
                dtype=axial_speed_mps.dtype,
                device=axial_speed_mps.device,
            )
            positive_high = torch.full_like(positive_low, 0.5 * math.pi)
            f_positive_low = detached_residual(positive_low)
            f_positive_high = detached_residual(positive_high)
            positive_valid = f_positive_low * f_positive_high <= 0.0

            negative_low = torch.full_like(positive_low, -0.25 * math.pi)
            negative_high = torch.full_like(positive_low, -epsilon)
            f_negative_low = detached_residual(negative_low)
            f_negative_high = detached_residual(negative_high)
            negative_valid = (f_negative_low < 0.0) & (f_negative_high > 0.0)

            reverse_low = positive_high
            reverse_high = torch.full_like(positive_low, math.pi - epsilon)
            f_reverse_low = f_positive_high
            f_reverse_high = detached_residual(reverse_high)
            reverse_valid = f_reverse_low * f_reverse_high <= 0.0

            low = torch.where(
                positive_valid,
                positive_low,
                torch.where(negative_valid, negative_low, reverse_low),
            )
            high = torch.where(
                positive_valid,
                positive_high,
                torch.where(negative_valid, negative_high, reverse_high),
            )
            f_low = torch.where(
                positive_valid,
                f_positive_low,
                torch.where(negative_valid, f_negative_low, f_reverse_low),
            )
            valid = positive_valid | negative_valid | reverse_valid
            if bool((~valid).any()):
                raise self._root_failure(~valid, "found no bracketed inflow-angle root")
            for _ in range(self.max_iterations):
                midpoint = 0.5 * (low + high)
                f_midpoint = detached_residual(midpoint)
                same_side = f_low * f_midpoint > 0.0
                low = torch.where(same_side, midpoint, low)
                f_low = torch.where(same_side, f_midpoint, f_low)
                high = torch.where(same_side, high, midpoint)
                if float((high - low).abs().max()) <= self.root_tolerance:
                    break
            unconverged = (high - low).abs() > self.root_tolerance
            if bool(unconverged.any()):
                raise self._root_failure(unconverged, "did not converge within the iteration limit")
            phi_star = 0.5 * (low + high)
            if not bool(torch.isfinite(phi_star).all()):
                raise self._root_failure(~torch.isfinite(phi_star), "returned a non-finite root")

        if not (
            axial_speed_mps.requires_grad
            or tangential_speed_mps.requires_grad
            or pitch_rad.requires_grad
        ):
            return phi_star
        with torch.enable_grad():
            phi_probe = phi_star.detach().requires_grad_(True)
            residual = self._induction_residual(
                phi_probe,
                axial_speed_mps,
                tangential_speed_mps,
                pitch_rad,
                clamp_for_root_search=True,
            )[0]
            derivative = torch.autograd.grad(
                residual.sum(), phi_probe, create_graph=True, retain_graph=True
            )[0]
            singular = (~torch.isfinite(derivative)) | (derivative.abs() < 1.0e-10)
            if bool(singular.detach().any()):
                raise self._root_failure(singular, "implicit derivative is singular")
            return phi_star.detach() - (residual - residual.detach()) / derivative.detach()

    def evaluate(
        self,
        local_speed_mps: Tensor,
        rotor_effective_speed_mps: Tensor,
        yaw_rad: Tensor,
        azimuth_rad: Tensor,
        rpm: Tensor,
        pitch_rad: Tensor,
        *,
        shaft_tilt_deg: float,
    ) -> BEMResult:
        """Evaluate BEM for ``[turbine, azimuth, radial, sample]`` inflow."""

        if local_speed_mps.ndim != 4:
            raise ValueError("local_speed_mps must have shape [turbine, azimuth, radial, sample].")
        if local_speed_mps.dtype != torch.float64:
            raise TypeError("DifferentiableBEM requires torch.float64 inputs.")
        if local_speed_mps.shape[2] != len(self.data.radial_positions_m):
            raise ValueError("BEM radial dimension must match the 21 YAML stations.")
        if rotor_effective_speed_mps.shape != (local_speed_mps.shape[0],):
            raise ValueError("rotor_effective_speed_mps must contain one value per turbine.")
        if yaw_rad.shape != (local_speed_mps.shape[0],):
            raise ValueError("yaw_rad must contain one value per turbine.")
        if azimuth_rad.shape != (local_speed_mps.shape[1],):
            raise ValueError("azimuth_rad must match the local-speed azimuth dimension.")
        if rpm.shape != (local_speed_mps.shape[0],) or pitch_rad.shape != rpm.shape:
            raise ValueError("RPM and pitch must contain one value per turbine.")
        finite_speeds = torch.isfinite(rotor_effective_speed_mps).all() & torch.isfinite(
            local_speed_mps
        ).all()
        if not bool(finite_speeds):
            raise ValueError("BEM speeds must be finite.")
        radial = torch.as_tensor(
            self.data.radial_positions_m,
            dtype=local_speed_mps.dtype,
            device=local_speed_mps.device,
        )[None, None, :, None]
        azimuth = azimuth_rad[None, :, None, None]
        yaw = yaw_rad[:, None, None, None]
        tilt = torch.as_tensor(
            math.radians(shaft_tilt_deg),
            dtype=local_speed_mps.dtype,
            device=local_speed_mps.device,
        )
        precone = torch.as_tensor(
            math.radians(self.data.precone_deg),
            dtype=local_speed_mps.dtype,
            device=local_speed_mps.device,
        )
        axial_speed = local_speed_mps * (
            torch.cos(yaw) * torch.cos(tilt) * torch.cos(precone)
            + torch.sin(precone)
            * (
                torch.sin(yaw) * torch.cos(tilt) * torch.sin(azimuth)
                + torch.sin(tilt) * torch.cos(azimuth)
            )
        )
        omega_rad_per_s = rpm[:, None, None, None] * (2.0 * math.pi / 60.0)
        tangential_speed = omega_rad_per_s * radial * torch.cos(precone) + local_speed_mps * (
            torch.sin(tilt) * torch.sin(azimuth)
            - torch.sin(yaw) * torch.cos(tilt) * torch.cos(azimuth)
        )
        phi = self._solve_phi(axial_speed, tangential_speed, pitch_rad)
        residual, axial_induction, tangential_induction, cl, cd = self._induction_residual(
            phi,
            axial_speed,
            tangential_speed,
            pitch_rad,
            clamp_for_root_search=True,
        )
        twist = torch.deg2rad(
            torch.as_tensor(
                self.data.twist_deg, dtype=local_speed_mps.dtype, device=local_speed_mps.device
            )
        )[None, None, :, None]
        alpha = phi - (twist + pitch_rad[:, None, None, None])
        out_of_range = torch.zeros_like(alpha, dtype=torch.bool)
        for radial_index, splines in enumerate(self._station_polars):
            lower = max(spline.alpha_rad[0] for spline in splines)
            upper = min(spline.alpha_rad[-1] for spline in splines)
            if self.polar_out_of_range_policy != "error":
                allowance_deg = (3.0 if self.polar_out_of_range_policy == "endpoint_hold_within_3deg"
                                 else 2.0)
                lower -= math.radians(allowance_deg)
                upper += math.radians(allowance_deg)
            out_of_range[:, :, radial_index, :] = (
                (alpha[:, :, radial_index, :] < lower)
                | (alpha[:, :, radial_index, :] > upper)
            )
        if bool(out_of_range.detach().any()):
            fraction = float(out_of_range.double().mean().detach())
            error = self._root_failure(out_of_range, "angle of attack lies outside polar data")
            raise RuntimeError(f"{error} Out-of-range fraction: {fraction:.3%}.")

        chord = torch.as_tensor(
            self.data.chord_m, dtype=local_speed_mps.dtype, device=local_speed_mps.device
        )[None, None, :, None]
        induced_axial = axial_speed * (1.0 - axial_induction)
        induced_tangential = tangential_speed * (1.0 + tangential_induction)
        relative_speed = torch.sqrt(induced_axial.square() + induced_tangential.square())
        # A narrow bisection bracket can surround a pole rather than a root.
        # Check the original induced-velocity direction before accepting loads.
        direction_residual = (
            induced_axial * torch.cos(phi) - induced_tangential * torch.sin(phi)
        ).abs() / relative_speed.clamp_min(1.0e-12)
        invalid_root = (~torch.isfinite(relative_speed)) | (direction_residual > 1.0e-5)
        if bool(invalid_root.detach().any()):
            raise self._root_failure(invalid_root, "inflow-angle root fails induced-velocity consistency")
        reynolds = (
            self.data.air_density_kg_per_m3
            * relative_speed
            * chord
            / self.data.dynamic_viscosity_kg_per_m_s
        )
        cl, cd = self._polar_values(alpha, reynolds, clamp_for_root_search=False)
        cn = cl * torch.cos(phi) + cd * torch.sin(phi)
        ct = cl * torch.sin(phi) - cd * torch.cos(phi)
        dynamic_pressure = 0.5 * self.data.air_density_kg_per_m3 * relative_speed.square()
        normal_force = dynamic_pressure * chord * cn
        tangential_force = dynamic_pressure * chord * ct

        radial_vector = torch.as_tensor(
            (self.data.hub_radius_m, *self.data.radial_positions_m, self.data.tip_radius_m),
            dtype=local_speed_mps.dtype,
            device=local_speed_mps.device,
        )
        zero_boundary = torch.zeros_like(normal_force[:, :, :1, :])
        full_normal = torch.cat((zero_boundary, normal_force, zero_boundary), dim=2)
        full_tangential = torch.cat((zero_boundary, tangential_force, zero_boundary), dim=2)
        moment_radius = radial_vector[None, None, :, None]
        blade_flap_moment = torch.trapezoid(full_normal * moment_radius, radial_vector, dim=2)
        blade_edge_moment = torch.trapezoid(full_tangential * moment_radius, radial_vector, dim=2)
        thrust = self.data.blade_count * torch.trapezoid(full_normal, radial_vector, dim=2)
        torque = self.data.blade_count * blade_edge_moment
        aerodynamic_power = torque * omega_rad_per_s[:, :, 0, :]
        electrical_power = self.generator_efficiency * aerodynamic_power
        return BEMResult(
            normal_force_n_per_m=normal_force,
            tangential_force_n_per_m=tangential_force,
            axial_induction=axial_induction,
            tangential_induction=tangential_induction,
            angle_of_attack_rad=alpha,
            lift_coefficient=cl,
            drag_coefficient=cd,
            relative_speed_mps=relative_speed,
            reynolds_number=reynolds,
            flap_moment_nm=blade_flap_moment,
            edge_aero_moment_nm=blade_edge_moment,
            thrust_n=thrust,
            torque_nm=torque,
            aerodynamic_power_w=aerodynamic_power,
            electrical_power_w=electrical_power,
            rpm=rpm,
            pitch_rad=pitch_rad,
        )
