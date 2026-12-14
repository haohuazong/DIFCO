"""Reproducible one-point Kaimal inflow for the V80 screening load model."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor


@dataclass(frozen=True)
class FilteredKaimalHistory:
    """Fine hub-height wind and one anti-aliased sample per nominal revolution.

    The standardized samples have zero sample mean and unit sample variance;
    load code scales them by each blade point's differentiable mean speed and TI.
    """

    fine_time_s: NDArray[np.float64]
    fine_speed_mps: NDArray[np.float64]
    filtered_fine_speed_mps: NDArray[np.float64]
    sample_time_s: NDArray[np.float64]
    sample_speed_mps: NDArray[np.float64]
    standardized_samples: NDArray[np.float64]
    rotation_period_s: float
    requested_duration_s: float
    fine_fft_duration_s: float
    coarse_nyquist_hz: float


@dataclass(frozen=True)
class AzimuthTimedKaimalHistory:
    """One shared fine trace sampled at each turbine's controlled rotor phase.

    Tensor arrays have shapes [turbine, revolution, azimuth].  The common
    anti-alias cutoff uses the slowest RPM in the active operating schedule.
    """

    fine_time_s: NDArray[np.float64]
    fine_speed_mps: NDArray[np.float64]
    filtered_fine_speed_mps: NDArray[np.float64]
    sample_time_s_by_turbine: Tensor
    standardized_samples_by_turbine: Tensor
    conservative_nyquist_hz: float
    fine_fft_duration_s: float


def generate_azimuth_timed_kaimal_history(
    mean_speed_mps: float,
    turbulence_intensity: float,
    rpm_by_turbine: Tensor,
    *,
    azimuth_count: int = 12,
    rotation_count: int = 64,
    minimum_schedule_rpm: float,
    longitudinal_length_scale_m: float = 340.2,
    fine_dt_s: float = 0.1,
    seed: int = 42,
) -> AzimuthTimedKaimalHistory:
    """Low-pass a common Kaimal trace and sample it at controlled blade times.

    The operating RPM is constant during each wind state.  Interpolation and
    finite-record variance matching remain differentiable with respect to RPM;
    the fixed Fourier filter depends only on the operating schedule and grid.
    """

    if rpm_by_turbine.ndim != 1 or rpm_by_turbine.dtype != torch.float64:
        raise ValueError("rpm_by_turbine must be a float64 vector.")
    if not math.isfinite(minimum_schedule_rpm) or minimum_schedule_rpm <= 0.0:
        raise ValueError("minimum_schedule_rpm must be positive and finite.")
    if azimuth_count < 2:
        raise ValueError("At least two azimuth positions are required.")
    if bool((~torch.isfinite(rpm_by_turbine)).any().detach()) or bool(
        (rpm_by_turbine < minimum_schedule_rpm - 1.0e-8).any().detach()
    ):
        raise ValueError("Rotor RPM must lie within the active operating schedule.")

    # The legacy generator supplies the same unit-variance fine Kaimal process.
    # Its once-per-revolution output is discarded; this mode filters anew for
    # the azimuth sampling rate.
    fine = generate_filtered_kaimal_history(
        mean_speed_mps,
        1.0,
        rotation_count=rotation_count,
        nominal_rotor_speed_rpm=minimum_schedule_rpm,
        longitudinal_length_scale_m=longitudinal_length_scale_m,
        fine_dt_s=fine_dt_s,
        seed=seed,
    )
    fine_unit = (fine.fine_speed_mps - mean_speed_mps) / mean_speed_mps
    frequencies_hz = np.fft.rfftfreq(fine_unit.size, fine_dt_s)
    cutoff_hz = min(
        azimuth_count * minimum_schedule_rpm / 120.0,
        0.5 / fine_dt_s,
    )
    coefficients = np.fft.rfft(fine_unit)
    coefficients[frequencies_hz >= cutoff_hz] = 0.0
    filtered_unit = np.fft.irfft(coefficients, n=fine_unit.size)

    # Append the periodic endpoint so every requested azimuth time is within
    # the interpolation domain, including grids finer than the 0.1 s source.
    grid_s = torch.arange(
        fine_unit.size + 1, dtype=rpm_by_turbine.dtype, device=rpm_by_turbine.device
    ) * fine_dt_s
    grid_unit = torch.as_tensor(
        np.concatenate((filtered_unit, filtered_unit[:1])),
        dtype=rpm_by_turbine.dtype,
        device=rpm_by_turbine.device,
    )
    revolution = torch.arange(
        rotation_count, dtype=rpm_by_turbine.dtype, device=rpm_by_turbine.device
    )
    azimuth_fraction = torch.arange(
        azimuth_count, dtype=rpm_by_turbine.dtype, device=rpm_by_turbine.device
    ) / azimuth_count
    sample_time_s = (
        revolution[None, :, None] + azimuth_fraction[None, None, :]
    ) * (60.0 / rpm_by_turbine[:, None, None])
    if bool((sample_time_s >= grid_s[-1]).any().detach()):
        raise ValueError("Fine Kaimal history does not cover every blade sample time.")
    right = torch.searchsorted(grid_s, sample_time_s.contiguous(), right=True)
    left = (right - 1).clamp(0, grid_s.numel() - 2)
    fraction = (sample_time_s - grid_s[left]) / fine_dt_s
    sampled = grid_unit[left] * (1.0 - fraction) + grid_unit[left + 1] * fraction
    sampled = sampled - sampled.mean(dim=(1, 2), keepdim=True)
    sample_std = sampled.square().mean(dim=(1, 2), keepdim=True).sqrt()
    if bool((sample_std <= 1.0e-12).any().detach()):
        raise ValueError("Azimuth-timed Kaimal samples have negligible variance.")
    sampled = sampled / sample_std
    sigma_mps = mean_speed_mps * turbulence_intensity
    return AzimuthTimedKaimalHistory(
        fine_time_s=fine.fine_time_s,
        fine_speed_mps=mean_speed_mps + sigma_mps * fine_unit,
        filtered_fine_speed_mps=mean_speed_mps + sigma_mps * filtered_unit,
        sample_time_s_by_turbine=sample_time_s,
        standardized_samples_by_turbine=sampled,
        conservative_nyquist_hz=cutoff_hz,
        fine_fft_duration_s=fine.fine_fft_duration_s,
    )


def generate_filtered_kaimal_history(
    mean_speed_mps: float,
    turbulence_intensity: float,
    *,
    rotation_count: int = 64,
    nominal_rotor_speed_rpm: float = 16.7,
    longitudinal_length_scale_m: float = 340.2,
    fine_dt_s: float = 0.1,
    seed: int = 42,
) -> FilteredKaimalHistory:
    """Generate a Kaimal Gaussian series, low-pass it, and sample every turn.

    ``turbulence_intensity`` is sigma_u / mean_speed_mps.  The fine grid has
    exactly ``fine_dt_s`` spacing; its FFT period rounds the requested number
    of revolutions upward by less than one fine time step.  The coarse samples
    are linearly interpolated at the exact nominal-revolution times, centered,
    and scaled to the requested sample standard deviation.
    """

    values = (
        mean_speed_mps,
        turbulence_intensity,
        nominal_rotor_speed_rpm,
        longitudinal_length_scale_m,
        fine_dt_s,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Kaimal inputs must be finite.")
    if (mean_speed_mps <= 0.0 or turbulence_intensity < 0.0
            or nominal_rotor_speed_rpm <= 0.0
            or longitudinal_length_scale_m <= 0.0 or fine_dt_s <= 0.0):
        raise ValueError("Speed, RPM, length scale, and time step must be positive; TI may be zero.")
    if rotation_count < 2:
        raise ValueError("At least two rotation samples are required.")

    rotation_period_s = 60.0 / nominal_rotor_speed_rpm
    requested_duration_s = rotation_count * rotation_period_s
    fine_count = math.ceil(requested_duration_s / fine_dt_s)
    fine_time_s = np.arange(fine_count, dtype=np.float64) * fine_dt_s
    fine_fft_duration_s = fine_count * fine_dt_s
    sample_time_s = np.arange(rotation_count, dtype=np.float64) * rotation_period_s
    frequency_hz = np.fft.rfftfreq(fine_count, fine_dt_s)
    frequency_step_hz = 1.0 / fine_fft_duration_s
    coarse_nyquist_hz = 0.5 / rotation_period_s

    # One-sided IEC Kaimal spectrum with unit variance before finite-record
    # normalization.  Complex Gaussian Fourier coefficients give random phase
    # and amplitude, with E[var(bin)] = S_u(f) * delta_f.
    length_over_speed_s = longitudinal_length_scale_m / mean_speed_mps
    spectrum = (
        4.0 * length_over_speed_s
        / (1.0 + 6.0 * frequency_hz * length_over_speed_s) ** (5.0 / 3.0)
    )
    rng = np.random.default_rng(seed)
    coefficients = np.zeros(frequency_hz.size, dtype=np.complex128)
    interior_count = frequency_hz.size - 2 if fine_count % 2 == 0 else frequency_hz.size - 1
    normal_real = rng.standard_normal(interior_count)
    normal_imag = rng.standard_normal(interior_count)
    coefficients[1 : 1 + interior_count] = (
        (fine_count / 2.0)
        * np.sqrt(spectrum[1 : 1 + interior_count] * frequency_step_hz)
        * (normal_real + 1j * normal_imag)
    )
    unit_fine = np.fft.irfft(coefficients, n=fine_count)
    unit_fine -= unit_fine.mean()
    unit_fine /= unit_fine.std()

    # Ideal anti-alias low-pass: discard harmonics above the coarse Nyquist.
    # The Nyquist bin is also excluded because its sampled phase is ambiguous.
    filtered_coefficients = np.fft.rfft(unit_fine)
    filtered_coefficients[frequency_hz >= coarse_nyquist_hz] = 0.0
    if not np.any(filtered_coefficients[1:]):
        # Tiny rotation_count values occur only in numerical smoke tests.
        filtered_coefficients[1] = np.fft.rfft(unit_fine)[1]
    unit_filtered_fine = np.fft.irfft(filtered_coefficients, n=fine_count)
    sampled_unit = np.interp(sample_time_s, fine_time_s, unit_filtered_fine)
    sampled_unit -= sampled_unit.mean()
    sampled_std = sampled_unit.std()
    if not math.isfinite(sampled_std) or sampled_std <= 1.0e-12:
        raise ValueError("Filtered Kaimal samples have negligible variance.")
    sampled_unit /= sampled_std

    sigma_mps = turbulence_intensity * mean_speed_mps
    return FilteredKaimalHistory(
        fine_time_s=fine_time_s,
        fine_speed_mps=mean_speed_mps + sigma_mps * unit_fine,
        filtered_fine_speed_mps=mean_speed_mps + sigma_mps * unit_filtered_fine,
        sample_time_s=sample_time_s,
        sample_speed_mps=mean_speed_mps + sigma_mps * sampled_unit,
        standardized_samples=sampled_unit,
        rotation_period_s=rotation_period_s,
        requested_duration_s=requested_duration_s,
        fine_fft_duration_s=fine_fft_duration_s,
        coarse_nyquist_hz=coarse_nyquist_hz,
    )
