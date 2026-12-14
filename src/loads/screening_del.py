"""Fast analytical blade-root DEL for large surrogate-label databases."""

from __future__ import annotations

import math

import numpy as np
import torch
from numpy.typing import NDArray

from .data import OperatingSchedule
from .model import V80LoadData


def maximum_projected_root_del_nm(
    effective_speed_mps: NDArray[np.float64],
    local_ti: NDArray[np.float64],
    data: V80LoadData,
    *,
    baseline_thrust_coefficient: float = 0.80,
    sn_slope: float = 10.0,
    reference_frequency_hz: float = 1.0,
    projection_count: int = 181,
) -> NDArray[np.float64]:
    """Return a spectral screening DEL for every state and turbine.

    The analytical signal contains the dominant and second-harmonic flapwise
    response of ``U(t)^2`` plus the rotating gravity edgewise moment.  For each
    projection angle ``phi``, harmonic range damage is accumulated with S-N
    slope ``m`` and divided by the 1 Hz reference cycle rate.  The maximum over
    ``phi in [0, pi]`` is returned.  There is no Goodman correction or safety
    factor.  This is a rapid screening label, not a certification load.
    """

    speed = np.asarray(effective_speed_mps, dtype=np.float64)
    ti = np.asarray(local_ti, dtype=np.float64)
    if speed.shape != ti.shape or speed.ndim != 2:
        raise ValueError("effective_speed_mps and local_ti must share [state, turbine] shape.")
    if min(baseline_thrust_coefficient, sn_slope, reference_frequency_hz) <= 0.0:
        raise ValueError("Thrust coefficient, S-N slope, and reference frequency must be positive.")
    rotor_radius_m = data.aerodynamic.tip_radius_m
    rotor_area_m2 = math.pi * rotor_radius_m**2
    thrust_n = (
        0.5
        * data.aerodynamic.air_density_kg_per_m3
        * rotor_area_m2
        * baseline_thrust_coefficient
        * speed**2
    )
    # One-blade root moment: one third of rotor thrust with a 2R/3
    # distributed-load lever arm.
    mean_flap_nm = (2.0 / 9.0) * thrust_n * rotor_radius_m
    turbulence_amplitude = np.sqrt(2.0) * ti
    flap_fundamental_nm = 2.0 * turbulence_amplitude * mean_flap_nm
    flap_second_nm = 0.5 * turbulence_amplitude**2 * mean_flap_nm
    gravity_edge_nm = data.blade_mass_kg * 9.80665 * data.blade_center_of_mass_m

    schedule = OperatingSchedule(data.aerodynamic)
    with torch.no_grad():
        rpm, _ = schedule.evaluate(torch.as_tensor(speed, dtype=torch.float64))
    rotor_frequency_hz = rpm.cpu().numpy() / 60.0
    angles = np.linspace(0.0, math.pi, projection_count, dtype=np.float64)
    flap_projection = np.abs(np.sin(angles))[None, None, :]
    edge_projection = np.abs(np.cos(angles))[None, None, :]
    accumulated = (
        (1.0 / 12.0)
        * (2.0 * flap_fundamental_nm[..., None] * flap_projection) ** sn_slope
        + (1.0 / 6.0)
        * (2.0 * flap_second_nm[..., None] * flap_projection) ** sn_slope
        + rotor_frequency_hz[..., None]
        * (2.0 * gravity_edge_nm * edge_projection) ** sn_slope
    ) / reference_frequency_hz
    return np.max(accumulated, axis=-1) ** (1.0 / sn_slope)
