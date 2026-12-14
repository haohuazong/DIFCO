"""Yaw-induced transverse velocity and wake-centre deflection models."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import torch
import torch.nn.functional as functional
from torch import Tensor

from difco.core.config import NumericalParameters, PhysicalParameters

from .expansion import WakeTerms, wake_terms


class ReferenceWakeTrajectory(Protocol):
    """Fields required from an upstream reference wake trajectory."""

    x_m: Tensor
    centre_y_m: Tensor
    sigma_y_m: Tensor
    transverse_induction_mps: Tensor
    inflow_speed_mps: Tensor


def transverse_induction_mps(
    streamwise_m: Tensor,
    diameter_m: Tensor,
    thrust_coefficient: Tensor,
    yaw_rad: Tensor,
    source_inflow_mps: Tensor,
    sigma_y_m: Tensor,
    sigma_z_m: Tensor,
    parameters: PhysicalParameters,
) -> Tensor:
    """Return the yaw-induced transverse velocity used by ``Wake_Cmp.m``."""

    sigma_y0 = parameters.initial_wake_width_coefficient * diameter_m * torch.cos(yaw_rad).clamp_min(
        parameters.minimum_radicand
    )
    sigma_z0 = parameters.initial_wake_width_coefficient * diameter_m
    erf_correction = 0.5 * (1.0 + torch.erf(streamwise_m / diameter_m))
    return (
        -thrust_coefficient
        * source_inflow_mps
        * torch.sin(yaw_rad)
        * sigma_y0
        * sigma_z0
        / (4.0 * sigma_y_m * sigma_z_m).clamp_min(parameters.minimum_radicand)
        * erf_correction
    )


def smooth_positive_streamwise_distance(
    streamwise_m: Tensor,
    diameter_m: Tensor,
    numerical: NumericalParameters,
) -> Tensor:
    """Smoothly approximate ``max(streamwise_m, 0)`` for layout gradients."""

    scale = numerical.smooth_upstream_temperature_diameters * diameter_m
    return functional.softplus(streamwise_m / scale) * scale


def integrated_deflection_m(
    streamwise_m: Tensor,
    diameter_m: Tensor,
    baseline_thrust_coefficient: Tensor,
    yaw_rad: Tensor,
    source_inflow_mps: Tensor,
    source_crossflow_mps: Tensor,
    turbulence_intensity: Tensor,
    parameters: PhysicalParameters,
    numerical: NumericalParameters,
    tip_speed_ratio: Tensor | None = None,
) -> Tensor:
    """Integrate smooth wake deflection on a fixed quadrature grid."""

    positive_distance = smooth_positive_streamwise_distance(
        streamwise_m, diameter_m, numerical
    )
    node_count = numerical.smooth_deflection_integration_points
    fraction = torch.linspace(
        0.0,
        1.0,
        node_count,
        dtype=streamwise_m.dtype,
        device=streamwise_m.device,
    )
    integration_x = positive_distance.unsqueeze(-1) * fraction
    diameter_nodes = diameter_m.unsqueeze(-1)
    yaw_nodes = yaw_rad.unsqueeze(-1)
    inflow_nodes = source_inflow_mps.unsqueeze(-1)
    terms = wake_terms(
        integration_x,
        diameter_nodes,
        baseline_thrust_coefficient.unsqueeze(-1),
        yaw_nodes,
        inflow_nodes,
        turbulence_intensity.unsqueeze(-1),
        parameters,
        None if tip_speed_ratio is None else tip_speed_ratio.unsqueeze(-1),
    )
    transverse = transverse_induction_mps(
        integration_x,
        diameter_nodes,
        terms.thrust_coefficient,
        yaw_nodes,
        inflow_nodes,
        terms.sigma_y_m,
        terms.sigma_z_m,
        parameters,
    )
    integrand = (
        transverse + source_crossflow_mps.unsqueeze(-1)
    ) / inflow_nodes.clamp_min(parameters.minimum_radicand)
    weights = torch.ones(
        node_count,
        dtype=streamwise_m.dtype,
        device=streamwise_m.device,
    )
    weights[0] = 0.5
    weights[-1] = 0.5
    step = positive_distance / (node_count - 1)
    integrated = (integrand * weights).sum(dim=-1) * step
    physical_offset = (
        parameters.physical_deflection_offset_diameters
        * diameter_m
        * torch.sin(yaw_rad)
    )
    return integrated - physical_offset


def linear_interpolate(x_m: Tensor, values: Tensor, query_m: Tensor) -> Tensor:
    """Linearly interpolate a monotonic trajectory and return NaN outside it."""

    right = torch.searchsorted(x_m, query_m)
    left = (right - 1).clamp(min=0, max=x_m.numel() - 2)
    right = right.clamp(min=1, max=x_m.numel() - 1)
    x0 = x_m[left]
    x1 = x_m[right]
    y0 = values[left]
    y1 = values[right]
    fraction = (query_m - x0) / (x1 - x0)
    interpolated = y0 + fraction * (y1 - y0)
    valid = (query_m >= x_m[0]) & (query_m <= x_m[-1])
    return torch.where(valid, interpolated, torch.full_like(interpolated, torch.nan))


def reference_deflection_m(
    relative_x_m: Tensor,
    terms: WakeTerms,
    transverse_induction: Tensor,
    source_x_m: Tensor,
    source_y_m: Tensor,
    diameter_m: Tensor,
    yaw_rad: Tensor,
    inflow_speed_mps: Tensor,
    crossflow_speed_mps: Tensor,
    upstream_sources: Sequence[ReferenceWakeTrajectory],
    parameters: PhysicalParameters,
    numerical: NumericalParameters,
) -> Tensor:
    """Reproduce the MATLAB ordered secondary-steering calculation."""

    step = relative_x_m[1] - relative_x_m[0]
    physical_offset = (
        parameters.physical_deflection_offset_diameters
        * diameter_m
        * torch.sin(yaw_rad)
    )
    sigma_y0 = parameters.initial_wake_width_coefficient * diameter_m * torch.cos(yaw_rad)
    sigma_z0 = parameters.initial_wake_width_coefficient * diameter_m

    if not upstream_sources:
        vi_max = -terms.thrust_coefficient * inflow_speed_mps * torch.sin(
            yaw_rad
        ) / 4.0
        erf_correction = 0.5 * (1.0 + torch.erf(relative_x_m / diameter_m))
        transverse_velocity = (
            (vi_max + crossflow_speed_mps)
            * sigma_y0
            * sigma_z0
            / (terms.sigma_y_m * terms.sigma_z_m).clamp_min(
                parameters.minimum_radicand
            )
            * erf_correction
        )
        offset = torch.cumsum(
            transverse_velocity / inflow_speed_mps * step,
            dim=0,
        )
        return offset - offset[0] - physical_offset

    background_crossflow = torch.zeros_like(relative_x_m)
    centreline_offset = torch.zeros_like(relative_x_m)
    for _ in range(numerical.reference_secondary_steering_iterations):
        transverse_velocity = transverse_induction + background_crossflow
        centreline_offset = torch.cumsum(
            transverse_velocity / inflow_speed_mps * step,
            dim=0,
        )
        centreline_offset = centreline_offset - centreline_offset[0] - physical_offset
        query_x = relative_x_m + source_x_m
        new_crossflow = torch.zeros_like(relative_x_m)
        for source in upstream_sources:
            vi = linear_interpolate(
                source.x_m, source.transverse_induction_mps, query_x
            )
            sigma_y = linear_interpolate(source.x_m, source.sigma_y_m, query_x)
            centre_y = linear_interpolate(source.x_m, source.centre_y_m, query_x)
            contribution = (
                vi
                * torch.exp(
                    -(centreline_offset + source_y_m - centre_y).square()
                    / (2.0 * sigma_y.square())
                )
                * source.inflow_speed_mps
                / inflow_speed_mps
            )
            new_crossflow = new_crossflow + torch.nan_to_num(contribution, nan=0.0)
        difference = (new_crossflow - background_crossflow).abs().max()
        background_crossflow = new_crossflow
        if float(difference.detach()) < 0.001 * float(inflow_speed_mps.detach()):
            break
    return centreline_offset
