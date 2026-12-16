"""Fixed-shape wake-superposition helpers for the smooth farm model."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from difco.core.config import NumericalParameters


def rotor_disk_quadrature(
    diameter_m: Tensor,
    points_per_axis: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return fixed rotor nodes for every target turbine.

    The nodes reproduce the 10 x 10 Cartesian rotor sampling in the MATLAB
    code. The boolean disk mask is fixed in normalised coordinates and therefore
    does not change when a layout coordinate changes.
    """

    normalised = torch.linspace(
        -0.5,
        0.5,
        points_per_axis,
        dtype=diameter_m.dtype,
        device=diameter_m.device,
    )
    y_normalised, z_normalised = torch.meshgrid(
        normalised,
        normalised,
        indexing="ij",
    )
    mask = y_normalised.square() + z_normalised.square() <= 0.25
    return (
        diameter_m[:, None, None] * y_normalised,
        diameter_m[:, None, None] * z_normalised,
        mask,
    )


def smooth_wake_gate(
    streamwise_m: Tensor,
    relative_crosswind_m: Tensor,
    sigma_y_m: Tensor,
    source_diameter_m: Tensor,
    numerical: NumericalParameters,
    *,
    source_dimension: int = 0,
) -> Tensor:
    """Return a smooth source-to-receiver wake-membership weight.

    This replaces the reference model's hard upstream and four-sigma tests.
    The diagonal is always zero, so a turbine cannot wake itself.
    """

    streamwise_scale = (
        numerical.smooth_upstream_temperature_diameters * source_diameter_m
    ).clamp_min(torch.finfo(streamwise_m.dtype).eps)
    crosswind_scale = (
        numerical.smooth_crosswind_temperature_diameters * source_diameter_m
    ).clamp_min(torch.finfo(streamwise_m.dtype).eps)
    upstream = torch.sigmoid(streamwise_m / streamwise_scale)
    crosswind = torch.sigmoid(
        (
            numerical.smooth_wake_cutoff_sigma * sigma_y_m
            - relative_crosswind_m.abs()
        )
        / crosswind_scale
    )
    source_dimension %= streamwise_m.ndim
    receiver_dimension = source_dimension + 1
    if receiver_dimension >= streamwise_m.ndim:
        raise ValueError("source_dimension must be followed by a receiver dimension.")
    count = streamwise_m.shape[source_dimension]
    if streamwise_m.shape[receiver_dimension] != count:
        raise ValueError("Source and receiver dimensions must have equal length.")
    diagonal = torch.eye(
        count,
        dtype=streamwise_m.dtype,
        device=streamwise_m.device,
    )
    diagonal_shape = [1] * streamwise_m.ndim
    diagonal_shape[source_dimension] = count
    diagonal_shape[receiver_dimension] = count
    diagonal = diagonal.reshape(diagonal_shape)
    return upstream * crosswind * (1.0 - diagonal)


def smooth_max_with_zero(values: Tensor, dim: int, temperature: float) -> Tensor:
    """Smoothly approximate max(0, values) while preserving zero at no wake."""

    if temperature <= 0.0:
        raise ValueError("temperature must be positive.")
    scale = torch.as_tensor(
        temperature,
        dtype=values.dtype,
        device=values.device,
    )
    zeros = torch.zeros_like(values.select(dim, 0).unsqueeze(dim))
    stacked = torch.cat((zeros, values), dim=dim)
    count = stacked.shape[dim]
    return scale * (
        torch.logsumexp(stacked / scale, dim=dim) - math.log(count)
    )


def gaussian_mixture_convection_speed_mps(
    convection_weighted_amplitude_m2ps2: Tensor,
    centre_y_m: Tensor,
    sigma_y_m: Tensor,
    sigma_z_m: Tensor,
    source_convection_speed_mps: Tensor,
    ambient_speed_mps: Tensor,
    *,
    iterations: int | None,
    minimum_radicand: float,
    source_dimension: int = 0,
) -> Tensor:
    """Return the global convection speed in m/s for each receiver.

    The inputs have shape ``[source, receiver]`` and define the smooth
    Gaussian mixture

    ``F_j(y, z) = sum_i A_ij G_ij(y, z)``,

    where ``A_ij = gate_ij * Uc_ij * deficit_ij``.  With iterations=None, solve
    the fixed point analytically. For a finite count, starting from
    ``max_i(Uc_ij)``, this evaluates the MATLAB Novel-method update a fixed
    number of times:

    ``Uc_next = integral(delta_u * (U_inf - delta_u)) / integral(delta_u)``,

    with ``delta_u = F / Uc``.  The two required Gaussian-plane integrals are
    evaluated analytically over the full plane, so tensor shapes remain fixed
    and all layout/yaw derivatives are retained.  ``iterations=0`` retains
    the initial maximum-convection estimate.
    """

    if iterations is not None and iterations < 0:
        raise ValueError("iterations must be non-negative.")
    expected_shape = convection_weighted_amplitude_m2ps2.shape
    if (
        convection_weighted_amplitude_m2ps2.ndim < 2
        or centre_y_m.shape != expected_shape
        or sigma_y_m.shape != expected_shape
        or sigma_z_m.shape != expected_shape
        or source_convection_speed_mps.shape != expected_shape
    ):
        raise ValueError(
            "All mixture inputs must share shape [..., source, receiver]."
        )
    source_dimension %= convection_weighted_amplitude_m2ps2.ndim
    if source_dimension != convection_weighted_amplitude_m2ps2.ndim - 2:
        raise ValueError("source_dimension must identify the penultimate dimension.")

    minimum = torch.as_tensor(
        minimum_radicand,
        dtype=convection_weighted_amplitude_m2ps2.dtype,
        device=convection_weighted_amplitude_m2ps2.device,
    )
    two_pi = torch.as_tensor(
        2.0 * math.pi,
        dtype=convection_weighted_amplitude_m2ps2.dtype,
        device=convection_weighted_amplitude_m2ps2.device,
    )

    first_integral = (
        convection_weighted_amplitude_m2ps2
        * two_pi
        * sigma_y_m
        * sigma_z_m
    ).sum(dim=-2)

    amplitude_i = convection_weighted_amplitude_m2ps2.unsqueeze(-2)
    amplitude_k = convection_weighted_amplitude_m2ps2.unsqueeze(-3)
    centre_i = centre_y_m.unsqueeze(-2)
    centre_k = centre_y_m.unsqueeze(-3)
    sigma_y_i = sigma_y_m.unsqueeze(-2)
    sigma_y_k = sigma_y_m.unsqueeze(-3)
    sigma_z_i = sigma_z_m.unsqueeze(-2)
    sigma_z_k = sigma_z_m.unsqueeze(-3)
    sigma_y_sum_squared = sigma_y_i.square() + sigma_y_k.square()
    sigma_z_sum_squared = sigma_z_i.square() + sigma_z_k.square()
    gaussian_product_integral = (
        two_pi
        * sigma_y_i
        * sigma_y_k
        / sigma_y_sum_squared.sqrt()
        * sigma_z_i
        * sigma_z_k
        / sigma_z_sum_squared.sqrt()
        * torch.exp(-0.5 * (centre_i - centre_k).square() / sigma_y_sum_squared)
    )
    second_integral = (
        amplitude_i * amplitude_k * gaussian_product_integral
    ).sum(dim=(-3, -2))

    return _convection_from_moments(
        first_integral, second_integral, source_convection_speed_mps,
        ambient_speed_mps, minimum, iterations,
    )


def _convection_from_moments(
    first_integral: Tensor,
    second_integral: Tensor,
    source_convection_speed_mps: Tensor,
    ambient_speed_mps: Tensor,
    minimum: Tensor,
    iterations: int | None,
) -> Tensor:
    """Solve at fixed Gaussian moments, independently of the outer farm sweeps."""
    if iterations is None:
        active = first_integral > minimum
        ratio = torch.where(active, second_integral / first_integral.clamp_min(minimum), 0.0)
        speed_sq = ambient_speed_mps.square()
        discriminant = speed_sq - 4.0 * ratio
        # Allow cancellation at the double root, never project invalid wakes onto it.
        tolerance = 16.0 * torch.finfo(discriminant.dtype).eps * speed_sq
        if discriminant.requires_grad:
            if bool((discriminant <= 0).any()):
                raise ValueError("Convection gradients require a positive discriminant.")
        elif bool((discriminant < -tolerance).any()):
            raise ValueError("No real convection speed: 4 M2/M1 exceeds ambient speed squared.")
        convection = 0.5 * (ambient_speed_mps + discriminant.clamp_min(0.0).sqrt())
        return torch.where(active, convection, ambient_speed_mps)

    convection = source_convection_speed_mps.max(dim=-2).values
    for _ in range(iterations):
        updated_convection = ambient_speed_mps - second_integral / (
            convection.clamp_min(minimum) * first_integral.clamp_min(minimum)
        )
        convection = torch.where(
            first_integral > minimum,
            updated_convection,
            ambient_speed_mps.expand_as(updated_convection),
        )
    return torch.where(
        first_integral > minimum,
        convection,
        ambient_speed_mps.expand_as(convection),
    )
