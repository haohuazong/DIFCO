"""Sampling-stable differentiable fatigue metrics for periodic rotor loads.

The optimisation proxy in this module operates on a complete, uniformly
sampled rotor revolution.  It decomposes each stress history into harmonics
and counts harmonic ``h`` as ``h`` cycles per revolution.  Consequently,
refining the azimuth grid does not create artificial cycles.  Discrete
turning-point rainflow remains an external audit and is deliberately not used
inside this differentiable path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class SpectralFatigueChannel:
    """Differentiable fatigue outputs for one stress or load channel.

    ``damage_by_turbine`` is lifetime Miner damage after retaining the most
    highly loaded root location. ``del_by_turbine`` is a conventional
    damage-equivalent *range* in the input units at ``reference_frequency_hz``.
    ``range_moment_rate_by_location`` stores the S-N range moment per second
    before the DEL root is taken.
    """

    damage_by_turbine: Tensor
    damage_by_location: Tensor
    del_by_turbine: Tensor
    range_moment_rate_by_location: Tensor


def harmonic_amplitudes(periodic_history: Tensor) -> Tensor:
    """Return one-sided harmonic amplitudes of a uniformly sampled cycle.

    The final dimension is azimuth.  The returned tensor has the same leading
    dimensions and ``floor(n_azimuth / 2) + 1`` harmonic bins.  The zero bin is
    identically zero because the mean is handled separately by the Goodman
    correction.
    """

    if periodic_history.ndim < 1 or periodic_history.shape[-1] < 2:
        raise ValueError("A periodic fatigue history needs at least two azimuth samples.")
    if periodic_history.dtype != torch.float64:
        raise TypeError("Periodic fatigue histories must use torch.float64.")
    if not bool(torch.isfinite(periodic_history).all().detach().cpu()):
        raise ValueError("Periodic fatigue histories must be finite.")

    sample_count = periodic_history.shape[-1]
    centred = periodic_history - periodic_history.mean(dim=-1, keepdim=True)
    coefficients = torch.fft.rfft(centred, dim=-1)
    scale = torch.full(
        (coefficients.shape[-1],),
        2.0 / sample_count,
        dtype=periodic_history.dtype,
        device=periodic_history.device,
    )
    scale[0] = 0.0
    if sample_count % 2 == 0:
        scale[-1] = 1.0 / sample_count
    return coefficients.abs() * scale


def spectral_fatigue_channel(
    stress_history_pa: Tensor,
    rpm_by_turbine: Tensor,
    *,
    sn_slope: float,
    ultimate_stress_pa: float,
    safety_factor: float,
    lifetime_years: float,
    smoothing_pa: float = 1.0e3,
    reference_frequency_hz: float = 1.0,
) -> SpectralFatigueChannel:
    """Return sampling-stable damage and DEL for periodic stress histories.

    Parameters
    ----------
    stress_history_pa:
        Tensor shaped ``[turbine, root_location, sample, azimuth]``.  ``sample``
        indexes modeled revolutions.  In the default azimuth-timed mode, each
        azimuth has its own wind value at the time the blade reaches it;
        legacy modes hold one turbulence value across a revolution.  The
        ``azimuth`` axis uniformly samples that revolution.
    rpm_by_turbine:
        Rotor speed shaped ``[turbine]``.

    Notes
    -----
    Each revolution is treated as periodic even when the wind varies within
    it.  The proxy assumes that distinct harmonics contribute additively to
    the S-N range moment.  Continuous detached rainflow is needed to audit
    cross-revolution cycles on retained candidate designs.
    """

    if stress_history_pa.ndim != 4:
        raise ValueError(
            "stress_history_pa must have shape [turbine, root_location, sample, azimuth]."
        )
    if rpm_by_turbine.shape != (stress_history_pa.shape[0],):
        raise ValueError("rpm_by_turbine must have shape [turbine].")
    scalar_values = (
        sn_slope,
        ultimate_stress_pa,
        safety_factor,
        lifetime_years,
        smoothing_pa,
        reference_frequency_hz,
    )
    if any(not math.isfinite(value) or value <= 0.0 for value in scalar_values):
        raise ValueError("Fatigue material, lifetime, smoothing, and DEL inputs must be positive.")
    if stress_history_pa.dtype != torch.float64 or rpm_by_turbine.dtype != torch.float64:
        raise TypeError("Fatigue histories and rotor speed must use torch.float64.")
    if bool((rpm_by_turbine <= 0.0).any().detach().cpu()):
        raise ValueError("Rotor speed must be positive for an operating fatigue state.")

    amplitudes_pa = harmonic_amplitudes(stress_history_pa)
    harmonic_order = torch.arange(
        amplitudes_pa.shape[-1],
        dtype=stress_history_pa.dtype,
        device=stress_history_pa.device,
    )
    # A small smooth norm makes the derivative finite when a harmonic vanishes.
    smoothed_amplitude_pa = torch.sqrt(
        amplitudes_pa.square() + float(smoothing_pa) ** 2
    ) - float(smoothing_pa)
    mean_stress_pa = stress_history_pa.mean(dim=-1)
    goodman_raw = 1.0 - mean_stress_pa / float(ultimate_stress_pa)
    goodman_denominator = 0.02 + 0.01 * torch.nn.functional.softplus(
        (goodman_raw - 0.02) / 0.01
    )

    equivalent_amplitude_pa = (
        smoothed_amplitude_pa
        / goodman_denominator.unsqueeze(-1)
    )
    damage_per_revolution = (
        harmonic_order
        * (
            float(safety_factor)
            * equivalent_amplitude_pa
            / float(ultimate_stress_pa)
        ).pow(float(sn_slope))
    ).sum(dim=-1).mean(dim=-1)

    revolutions_per_second = rpm_by_turbine / 60.0
    lifetime_seconds = float(lifetime_years) * 365.25 * 24.0 * 3600.0
    damage_by_location = (
        damage_per_revolution
        * revolutions_per_second[:, None]
        * lifetime_seconds
    )

    range_moment_per_revolution = (
        harmonic_order * (2.0 * smoothed_amplitude_pa).pow(float(sn_slope))
    ).sum(dim=-1).mean(dim=-1)
    range_moment_rate = (
        range_moment_per_revolution * revolutions_per_second[:, None]
    )
    del_by_location = (
        range_moment_rate / float(reference_frequency_hz)
    ).clamp_min(0.0).pow(1.0 / float(sn_slope))
    return SpectralFatigueChannel(
        damage_by_turbine=damage_by_location.amax(dim=1),
        damage_by_location=damage_by_location,
        del_by_turbine=del_by_location.amax(dim=1),
        range_moment_rate_by_location=range_moment_rate,
    )
