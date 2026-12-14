"""Differentiable thrust, induction, expansion, and deficit relations."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch import Tensor

from difco.core.config import PhysicalParameters


@dataclass
class WakeTerms:
    """Pointwise source-wake quantities.

    deficit_mps follows the MATLAB variable us. Despite its name in comments in
    the MATLAB file, it is the velocity deficit used by Wake_Combination.
    """

    thrust_coefficient: Tensor
    axial_induction: Tensor
    near_wake_length_m: Tensor
    sigma_y_m: Tensor
    sigma_z_m: Tensor
    deficit_mps: Tensor
    convection_speed_mps: Tensor


def yawed_thrust_coefficient(
    baseline_thrust_coefficient: Tensor,
    yaw_rad: Tensor,
    parameters: PhysicalParameters,
) -> Tensor:
    """Return C_T = C_T0 cos(beta)^N_Ct with a positive cosine domain."""

    cosine = torch.cos(yaw_rad).clamp_min(parameters.minimum_radicand)
    return baseline_thrust_coefficient * cosine.pow(parameters.thrust_yaw_exponent)


def axial_induction_factor(
    thrust_coefficient: Tensor,
    yaw_rad: Tensor,
    parameters: PhysicalParameters,
) -> Tensor:
    """Return the yaw-corrected axial induction factor used in MATLAB."""

    cosine = torch.cos(yaw_rad).clamp_min(parameters.minimum_radicand)
    radicand = (1.0 - thrust_coefficient / cosine).clamp_min(
        parameters.minimum_radicand
    )
    return 0.5 * (1.0 - torch.sqrt(radicand))


def near_wake_length_m(
    thrust_coefficient: Tensor,
    turbulence_intensity: Tensor,
    diameter_m: Tensor,
    parameters: PhysicalParameters,
    tip_speed_ratio: Tensor | None = None,
) -> Tensor:
    """Translate NearWake_Length from Wake_Cmp.m."""

    ct = thrust_coefficient.clamp(
        min=parameters.minimum_radicand,
        max=1.0 - parameters.minimum_radicand,
    )
    m_value = torch.rsqrt(1.0 - ct)
    rotor_radius = 0.5 * diameter_m * torch.sqrt((m_value + 1.0) / 2.0)
    atmospheric_expansion = (
        parameters.near_wake_turbulence_coefficient * turbulence_intensity
        + parameters.near_wake_turbulence_offset
    )
    momentum_expansion = (1.0 - m_value) * torch.sqrt(parameters.near_wake_momentum_sqrt_offset + m_value) / (
        parameters.near_wake_momentum_denominator * (1.0 + m_value)
    )
    tip_speed_expansion = parameters.near_wake_rotation_coefficient * parameters.blade_count * (
        parameters.tip_speed_ratio if tip_speed_ratio is None else tip_speed_ratio
    )
    expansion = torch.sqrt(
        atmospheric_expansion.square()
        + momentum_expansion.square()
        + torch.as_tensor(
            tip_speed_expansion,
            dtype=diameter_m.dtype,
            device=diameter_m.device,
        ).square()
    )
    numerator = torch.sqrt(parameters.near_wake_shape_a_offset + parameters.near_wake_shape_a_slope * m_value) * (
        1.0 - torch.sqrt(parameters.near_wake_shape_b_offset + parameters.near_wake_shape_b_slope * m_value)
    )
    denominator = (
        (1.0 - torch.sqrt(parameters.near_wake_shape_a_offset + parameters.near_wake_shape_a_slope * m_value))
        * torch.sqrt(parameters.near_wake_shape_b_offset + parameters.near_wake_shape_b_slope * m_value)
        * expansion
    ).clamp_min(parameters.minimum_radicand)
    return numerator * rotor_radius / denominator


def wake_terms(
    streamwise_m: Tensor,
    diameter_m: Tensor,
    baseline_thrust_coefficient: Tensor,
    yaw_rad: Tensor,
    source_inflow_mps: Tensor,
    turbulence_intensity: Tensor,
    parameters: PhysicalParameters,
    tip_speed_ratio: Tensor | None = None,
) -> WakeTerms:
    """Evaluate the analytical source wake at a streamwise distance.

    All arguments support PyTorch broadcasting. This makes the function usable
    for one reference wake, every source-target pair, or quadrature nodes.
    """

    ct = yawed_thrust_coefficient(
        baseline_thrust_coefficient,
        yaw_rad,
        parameters,
    )
    induction = axial_induction_factor(ct, yaw_rad, parameters)
    near_length = near_wake_length_m(
        ct,
        turbulence_intensity,
        diameter_m,
        parameters,
        tip_speed_ratio,
    )
    cosine = torch.cos(yaw_rad).clamp_min(parameters.minimum_radicand)
    sigma_y0 = parameters.initial_wake_width_coefficient * diameter_m * cosine
    sigma_z0 = parameters.initial_wake_width_coefficient * diameter_m
    expansion = (
        parameters.wake_expansion_ti_coefficient * turbulence_intensity
        + parameters.wake_expansion_offset
    )
    erf_correction = 0.5 * (1.0 + torch.erf(streamwise_m / diameter_m))
    sigma_y = sigma_y0 + expansion * functional.softplus(
        streamwise_m / diameter_m - near_length / diameter_m
    ) * diameter_m
    sigma_z = sigma_z0 - sigma_y0 + sigma_y
    deficit_radicand = (
        1.0
        - ct
        * erf_correction
        * diameter_m.square()
        / (8.0 * sigma_y * sigma_z).clamp_min(parameters.minimum_radicand)
    ).clamp_min(parameters.minimum_radicand)
    deficit = source_inflow_mps * (1.0 - torch.sqrt(deficit_radicand))
    convection = source_inflow_mps - 0.5 * deficit
    return WakeTerms(
        thrust_coefficient=ct,
        axial_induction=induction,
        near_wake_length_m=near_length,
        sigma_y_m=sigma_y,
        sigma_z_m=sigma_z,
        deficit_mps=deficit,
        convection_speed_mps=convection,
    )
