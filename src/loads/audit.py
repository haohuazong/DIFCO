"""Detached rainflow/Goodman/Miner audit for differentiable fatigue damage.

The functions in this module deliberately leave the PyTorch graph.  Rainflow
turning-point decisions are discrete, so this oracle is for saved designs and
calibration checks only, never for the optimisation loss.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .types import FatigueResult, LoadStateHistories


@dataclass(frozen=True)
class FatigueAuditResult:
    """Rainflow/Goodman/Miner audit values for a completed design."""

    miner_damage_by_turbine: np.ndarray
    miner_damage_by_state: np.ndarray
    combined_del_pa_by_turbine: np.ndarray | None = None
    combined_del_pa_by_state: np.ndarray | None = None
    flapwise_miner_damage_by_turbine: np.ndarray | None = None
    flapwise_miner_damage_by_state: np.ndarray | None = None
    flapwise_del_pa_by_turbine: np.ndarray | None = None
    flapwise_del_pa_by_state: np.ndarray | None = None
    edgewise_miner_damage_by_turbine: np.ndarray | None = None
    edgewise_miner_damage_by_state: np.ndarray | None = None
    edgewise_del_pa_by_turbine: np.ndarray | None = None
    edgewise_del_pa_by_state: np.ndarray | None = None

    @property
    def maximum_miner_damage(self) -> float:
        """Return the maximum audited turbine value."""

        return float(np.max(self.miner_damage_by_turbine))

    @property
    def miner_proxy_by_turbine(self) -> np.ndarray:
        """Compatibility alias for pre-Miner audit consumers."""

        return self.miner_damage_by_turbine

    @property
    def miner_proxy_by_state(self) -> np.ndarray:
        """Compatibility alias for pre-Miner audit consumers."""

        return self.miner_damage_by_state

    @property
    def maximum_miner_proxy(self) -> float:
        """Compatibility alias for :attr:`maximum_miner_damage`."""

        return self.maximum_miner_damage


def _turning_points(values: np.ndarray) -> np.ndarray:
    """Return endpoints and sign-changing interior points of one history."""

    if values.ndim != 1 or values.size < 2:
        raise ValueError("A stress history must be one-dimensional with two samples.")
    reduced = [float(values[0])]
    for value in values[1:]:
        if value != reduced[-1]:
            reduced.append(float(value))
    if len(reduced) < 2:
        return np.asarray(reduced, dtype=np.float64)
    reduced_array = np.asarray(reduced, dtype=np.float64)
    slopes = np.diff(reduced_array)
    indices = np.concatenate(
        (
            np.array([0]),
            np.nonzero(slopes[:-1] * slopes[1:] < 0.0)[0] + 1,
            np.array([reduced_array.size - 1]),
        )
    )
    return reduced_array[indices]


def rainflow_cycles(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return rainflow stress ranges, means, and counts for one history."""

    points = _turning_points(np.asarray(values, dtype=np.float64))
    stack: list[float] = []
    ranges: list[float] = []
    means: list[float] = []
    counts: list[float] = []
    for point in points:
        stack.append(float(point))
        while len(stack) >= 3:
            newer_range = abs(stack[-1] - stack[-2])
            older_range = abs(stack[-2] - stack[-3])
            if newer_range < older_range:
                break
            ranges.append(older_range)
            means.append(0.5 * (stack[-2] + stack[-3]))
            if len(stack) == 3:
                counts.append(0.5)
                stack.pop(0)
            else:
                counts.append(1.0)
                stack[-3:-1] = []
    for left, right in zip(stack, stack[1:]):
        ranges.append(abs(right - left))
        means.append(0.5 * (left + right))
        counts.append(0.5)
    return (
        np.asarray(ranges, dtype=np.float64),
        np.asarray(means, dtype=np.float64),
        np.asarray(counts, dtype=np.float64),
    )


def rainflow_ranges_and_counts(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return rainflow ranges and counts for compatibility with basic callers."""

    ranges, _, counts = rainflow_cycles(values)
    return ranges, counts


def _closed_periodic_cycles(
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rainflow-count one closed periodic history without endpoint artefacts."""

    history = np.asarray(values, dtype=np.float64)
    if history.ndim != 1 or history.size < 2:
        raise ValueError("A periodic history needs at least two samples.")
    start = int(np.argmax(history))
    rotated = np.roll(history, -start)
    closed = np.concatenate((rotated, rotated[:1]))
    return rainflow_cycles(closed)


@dataclass(frozen=True)
class _PeriodicChannelAudit:
    damage_by_turbine: np.ndarray
    damage_by_state: np.ndarray
    del_pa_by_turbine: np.ndarray
    del_pa_by_state: np.ndarray


def _audit_periodic_channel(
    periodic_histories_pa: np.ndarray,
    durations_s: np.ndarray,
    probabilities: np.ndarray,
    *,
    sn_slope: float,
    ultimate_stress_pa: float,
    safety_factor: float,
    lifetime_years: float,
    reference_frequency_hz: float,
) -> _PeriodicChannelAudit:
    """Audit one ``[state,turbine,location,sample,azimuth]`` channel."""

    histories = np.asarray(periodic_histories_pa, dtype=np.float64)
    if histories.ndim != 5:
        raise ValueError(
            "Periodic stress histories must have shape "
            "[state, turbine, root_location, sample, azimuth]."
        )
    if durations_s.shape != histories.shape[:2]:
        raise ValueError("Simulation durations must have shape [state, turbine].")
    if probabilities.shape != (histories.shape[0],):
        raise ValueError("State probabilities must have shape [state].")
    lifetime_seconds = lifetime_years * 365.25 * 24.0 * 3600.0
    damage_by_state = np.zeros(histories.shape[:2], dtype=np.float64)
    del_by_state = np.zeros(histories.shape[:2], dtype=np.float64)
    for state_index in range(histories.shape[0]):
        for turbine_index in range(histories.shape[1]):
            duration_s = float(durations_s[state_index, turbine_index])
            if duration_s <= 0.0:
                raise ValueError("Simulation durations must be positive.")
            location_damage: list[float] = []
            location_del: list[float] = []
            for location_histories in histories[state_index, turbine_index]:
                damage_sum = 0.0
                range_moment = 0.0
                for sample_history in location_histories:
                    ranges, means, counts = _closed_periodic_cycles(sample_history)
                    if ranges.size == 0:
                        continue
                    denominator = np.maximum(
                        1.0 - means / ultimate_stress_pa, 0.02
                    )
                    equivalent_stress = 0.5 * ranges / denominator
                    damage_sum += float(
                        np.sum(
                            counts
                            * (
                                safety_factor
                                * equivalent_stress
                                / ultimate_stress_pa
                            )
                            ** sn_slope
                        )
                    )
                    range_moment += float(np.sum(counts * ranges**sn_slope))
                location_damage.append(damage_sum * lifetime_seconds / duration_s)
                reference_cycles = reference_frequency_hz * duration_s
                location_del.append(
                    (range_moment / reference_cycles) ** (1.0 / sn_slope)
                    if range_moment > 0.0
                    else 0.0
                )
            damage_by_state[state_index, turbine_index] = max(
                location_damage, default=0.0
            )
            del_by_state[state_index, turbine_index] = max(
                location_del, default=0.0
            )
    damage_by_turbine = np.sum(
        damage_by_state * probabilities[:, None], axis=0
    )
    del_by_turbine = np.sum(
        del_by_state**sn_slope * probabilities[:, None], axis=0
    ) ** (1.0 / sn_slope)
    return _PeriodicChannelAudit(
        damage_by_turbine=damage_by_turbine,
        damage_by_state=damage_by_state,
        del_pa_by_turbine=del_by_turbine,
        del_pa_by_state=del_by_state,
    )


def _audit_continuous_channel(
    histories_pa: np.ndarray,
    durations_s: np.ndarray,
    probabilities: np.ndarray,
    *,
    sn_slope: float,
    ultimate_stress_pa: float,
    safety_factor: float,
    lifetime_years: float,
    reference_frequency_hz: float,
) -> _PeriodicChannelAudit:
    """Rainflow-count the ordered 64-revolution record without closing each turn."""

    histories = np.asarray(histories_pa, dtype=np.float64)
    if histories.ndim != 4:
        raise ValueError("Continuous stress must have [state,turbine,location,time] shape.")
    if durations_s.shape != histories.shape[:2] or probabilities.shape != (histories.shape[0],):
        raise ValueError("Continuous stress durations or probabilities have wrong shape.")
    lifetime_seconds = lifetime_years * 365.25 * 24.0 * 3600.0
    damage_by_state = np.zeros(histories.shape[:2], dtype=np.float64)
    del_by_state = np.zeros_like(damage_by_state)
    for state_index in range(histories.shape[0]):
        for turbine_index in range(histories.shape[1]):
            duration_s = float(durations_s[state_index, turbine_index])
            if not np.isfinite(duration_s) or duration_s <= 0.0:
                raise ValueError("Simulation durations must be finite and positive.")
            location_damage: list[float] = []
            location_del: list[float] = []
            for history in histories[state_index, turbine_index]:
                ranges, means, counts = rainflow_cycles(history)
                if ranges.size == 0:
                    location_damage.append(0.0)
                    location_del.append(0.0)
                    continue
                denominator = np.maximum(1.0 - means / ultimate_stress_pa, 0.02)
                equivalent_stress = 0.5 * ranges / denominator
                damage = np.sum(
                    counts
                    * (safety_factor * equivalent_stress / ultimate_stress_pa) ** sn_slope
                )
                range_moment = np.sum(counts * ranges**sn_slope)
                location_damage.append(float(damage * lifetime_seconds / duration_s))
                location_del.append(
                    float((range_moment / (reference_frequency_hz * duration_s))
                          ** (1.0 / sn_slope))
                )
            damage_by_state[state_index, turbine_index] = max(location_damage)
            del_by_state[state_index, turbine_index] = max(location_del)
    return _PeriodicChannelAudit(
        damage_by_turbine=np.sum(damage_by_state * probabilities[:, None], axis=0),
        damage_by_state=damage_by_state,
        del_pa_by_turbine=np.sum(
            del_by_state**sn_slope * probabilities[:, None], axis=0
        ) ** (1.0 / sn_slope),
        del_pa_by_state=del_by_state,
    )


def damage_equivalent_load(
    values: np.ndarray,
    duration_s: float,
    *,
    sn_slope: float = 10.0,
    reference_frequency_hz: float = 1.0,
) -> float:
    """Return the rainflow damage-equivalent range in the input load units.

    The reference cycle count is ``reference_frequency_hz * duration_s``.
    This conventional DEL intentionally excludes Goodman correction and safety
    factors.  Those assumptions belong to Miner-damage calculations, whereas
    DEL retains the units of the supplied load history.
    """

    if duration_s <= 0.0 or sn_slope <= 0.0 or reference_frequency_hz <= 0.0:
        raise ValueError("DEL duration, S-N slope, and reference frequency must be positive.")
    ranges, _, counts = rainflow_cycles(np.asarray(values, dtype=np.float64))
    if ranges.size == 0:
        return 0.0
    reference_cycles = reference_frequency_hz * duration_s
    return float(np.sum(counts * ranges**sn_slope) / reference_cycles) ** (
        1.0 / sn_slope
    )


def state_rainflow_dels_pa(
    histories: LoadStateHistories, *, sn_slope: float, reference_frequency_hz: float
) -> np.ndarray:
    """Continuous-record DELs [turbine, combined/flapwise/edgewise] in Pa."""
    durations = histories.duration_s.detach().cpu().numpy()
    channels = (histories.combined_periodic_pa, histories.flapwise_periodic_pa,
                histories.edgewise_periodic_pa)
    dels = np.empty((len(durations), len(channels)), dtype=np.float64)
    for channel_index, channel in enumerate(channels):
        # Preserve the chronological sequence across revolution boundaries.
        traces = channel.detach().flatten(-2).cpu().numpy()
        for turbine, (locations, duration) in enumerate(zip(traces, durations)):
            dels[turbine, channel_index] = max(
                damage_equivalent_load(trace, duration, sn_slope=sn_slope,
                                       reference_frequency_hz=reference_frequency_hz)
                for trace in locations
            )
    return dels


def fatigue_root_moment_del_nm(
    fatigue_result: FatigueResult,
    *,
    root_section_modulus_m3: float,
    sn_slope: float = 10.0,
    reference_frequency_hz: float = 1.0,
) -> np.ndarray:
    """Return maximum projected blade-root moment DEL by state and turbine.

    Stress histories have shape ``[state, turbine, root_location, time]``.
    Multiplication by the circular-root section modulus reconstructs the
    projected bending-moment history at every audited root location.  The
    maximum location is retained, matching the established Stanley Figure 9
    validation convention.  The result is a screening-level quantity with
    units N m and shape ``[state, turbine]``.
    """

    if root_section_modulus_m3 <= 0.0:
        raise ValueError("root_section_modulus_m3 must be positive.")
    histories_pa = fatigue_result.stress_history_pa_by_state.detach().cpu().numpy()
    durations_s = fatigue_result.simulation_duration_s_by_state.detach().cpu().numpy()
    if histories_pa.ndim != 4:
        raise ValueError(
            "Stress histories must have shape [state, turbine, root_location, time]."
        )
    if durations_s.shape != histories_pa.shape[:2]:
        raise ValueError("Simulation durations must have shape [state, turbine].")
    output = np.zeros(histories_pa.shape[:2], dtype=np.float64)
    histories_nm = histories_pa * root_section_modulus_m3
    for state_index in range(histories_nm.shape[0]):
        for turbine_index in range(histories_nm.shape[1]):
            output[state_index, turbine_index] = max(
                (
                    damage_equivalent_load(
                        history,
                        float(durations_s[state_index, turbine_index]),
                        sn_slope=sn_slope,
                        reference_frequency_hz=reference_frequency_hz,
                    )
                    for history in histories_nm[state_index, turbine_index]
                ),
                default=0.0,
            )
    return output


def audit_fatigue_result(
    fatigue_result: FatigueResult,
    *,
    sn_slope: float,
    ultimate_stress_pa: float,
    safety_factor: float,
    lifetime_years: float,
    reference_frequency_hz: float = 1.0,
    history_mode: Literal["per_revolution", "continuous"] = "per_revolution",
) -> FatigueAuditResult:
    """Apply detached rainflow, Goodman correction, and Miner accumulation."""

    if min(
        sn_slope,
        ultimate_stress_pa,
        safety_factor,
        lifetime_years,
        reference_frequency_hz,
    ) <= 0.0:
        raise ValueError("S-N, Goodman, safety-factor, and lifetime values must be positive.")
    if history_mode not in {"per_revolution", "continuous"}:
        raise ValueError("history_mode must be 'per_revolution' or 'continuous'.")
    histories = fatigue_result.stress_history_pa_by_state.detach().cpu().numpy()
    periodic_histories = (
        None
        if fatigue_result.periodic_stress_pa_by_state is None
        else fatigue_result.periodic_stress_pa_by_state.detach().cpu().numpy()
    )
    probabilities = fatigue_result.state_probabilities.detach().cpu().numpy()
    durations_s = fatigue_result.simulation_duration_s_by_state.detach().cpu().numpy()
    if histories.ndim != 4:
        raise ValueError("Stress histories must have shape [state, turbine, root_location, time].")
    if history_mode == "continuous":
        channel_kwargs = dict(
            durations_s=durations_s,
            probabilities=probabilities,
            sn_slope=sn_slope,
            ultimate_stress_pa=ultimate_stress_pa,
            safety_factor=safety_factor,
            lifetime_years=lifetime_years,
            reference_frequency_hz=reference_frequency_hz,
        )
        combined = _audit_continuous_channel(histories, **channel_kwargs)
        flapwise = (
            None if fatigue_result.flapwise_periodic_stress_pa_by_state is None
            else _audit_continuous_channel(
                fatigue_result.flapwise_periodic_stress_pa_by_state.detach()
                .cpu().numpy().reshape(*fatigue_result.flapwise_periodic_stress_pa_by_state.shape[:3], -1),
                **channel_kwargs,
            )
        )
        edgewise = (
            None if fatigue_result.edgewise_periodic_stress_pa_by_state is None
            else _audit_continuous_channel(
                fatigue_result.edgewise_periodic_stress_pa_by_state.detach()
                .cpu().numpy().reshape(*fatigue_result.edgewise_periodic_stress_pa_by_state.shape[:3], -1),
                **channel_kwargs,
            )
        )
        return FatigueAuditResult(
            miner_damage_by_turbine=combined.damage_by_turbine,
            miner_damage_by_state=combined.damage_by_state,
            combined_del_pa_by_turbine=combined.del_pa_by_turbine,
            combined_del_pa_by_state=combined.del_pa_by_state,
            flapwise_miner_damage_by_turbine=(
                None if flapwise is None else flapwise.damage_by_turbine
            ),
            flapwise_miner_damage_by_state=(
                None if flapwise is None else flapwise.damage_by_state
            ),
            flapwise_del_pa_by_turbine=(
                None if flapwise is None else flapwise.del_pa_by_turbine
            ),
            flapwise_del_pa_by_state=(
                None if flapwise is None else flapwise.del_pa_by_state
            ),
            edgewise_miner_damage_by_turbine=(
                None if edgewise is None else edgewise.damage_by_turbine
            ),
            edgewise_miner_damage_by_state=(
                None if edgewise is None else edgewise.damage_by_state
            ),
            edgewise_del_pa_by_turbine=(
                None if edgewise is None else edgewise.del_pa_by_turbine
            ),
            edgewise_del_pa_by_state=(
                None if edgewise is None else edgewise.del_pa_by_state
            ),
        )
    if periodic_histories is not None:
        combined = _audit_periodic_channel(
            periodic_histories,
            durations_s,
            probabilities,
            sn_slope=sn_slope,
            ultimate_stress_pa=ultimate_stress_pa,
            safety_factor=safety_factor,
            lifetime_years=lifetime_years,
            reference_frequency_hz=reference_frequency_hz,
        )
        flapwise = (
            None
            if fatigue_result.flapwise_periodic_stress_pa_by_state is None
            else _audit_periodic_channel(
                fatigue_result.flapwise_periodic_stress_pa_by_state.detach()
                .cpu()
                .numpy(),
                durations_s,
                probabilities,
                sn_slope=sn_slope,
                ultimate_stress_pa=ultimate_stress_pa,
                safety_factor=safety_factor,
                lifetime_years=lifetime_years,
                reference_frequency_hz=reference_frequency_hz,
            )
        )
        edgewise = (
            None
            if fatigue_result.edgewise_periodic_stress_pa_by_state is None
            else _audit_periodic_channel(
                fatigue_result.edgewise_periodic_stress_pa_by_state.detach()
                .cpu()
                .numpy(),
                durations_s,
                probabilities,
                sn_slope=sn_slope,
                ultimate_stress_pa=ultimate_stress_pa,
                safety_factor=safety_factor,
                lifetime_years=lifetime_years,
                reference_frequency_hz=reference_frequency_hz,
            )
        )
        return FatigueAuditResult(
            miner_damage_by_turbine=combined.damage_by_turbine,
            miner_damage_by_state=combined.damage_by_state,
            combined_del_pa_by_turbine=combined.del_pa_by_turbine,
            combined_del_pa_by_state=combined.del_pa_by_state,
            flapwise_miner_damage_by_turbine=(
                None if flapwise is None else flapwise.damage_by_turbine
            ),
            flapwise_miner_damage_by_state=(
                None if flapwise is None else flapwise.damage_by_state
            ),
            flapwise_del_pa_by_turbine=(
                None if flapwise is None else flapwise.del_pa_by_turbine
            ),
            flapwise_del_pa_by_state=(
                None if flapwise is None else flapwise.del_pa_by_state
            ),
            edgewise_miner_damage_by_turbine=(
                None if edgewise is None else edgewise.damage_by_turbine
            ),
            edgewise_miner_damage_by_state=(
                None if edgewise is None else edgewise.damage_by_state
            ),
            edgewise_del_pa_by_turbine=(
                None if edgewise is None else edgewise.del_pa_by_turbine
            ),
            edgewise_del_pa_by_state=(
                None if edgewise is None else edgewise.del_pa_by_state
            ),
        )
    by_state = np.zeros(histories.shape[:2], dtype=np.float64)
    lifetime_seconds = lifetime_years * 365.25 * 24.0 * 3600.0
    for state_index in range(histories.shape[0]):
        for turbine_index in range(histories.shape[1]):
            location_damage: list[float] = []
            for location_index in range(histories.shape[2]):
                sample_histories = (
                    [histories[state_index, turbine_index, location_index]]
                    if periodic_histories is None
                    else periodic_histories[
                        state_index, turbine_index, location_index
                    ]
                )
                damage = 0.0
                for sample_history in sample_histories:
                    if periodic_histories is None:
                        ranges, means, counts = rainflow_cycles(sample_history)
                    else:
                        ranges, means, counts = _closed_periodic_cycles(sample_history)
                    if ranges.size == 0:
                        continue
                    denominator = np.maximum(1.0 - means / ultimate_stress_pa, 0.02)
                    equivalent_stress = 0.5 * ranges / denominator
                    damage += float(
                        np.sum(
                            counts
                            * (safety_factor * equivalent_stress / ultimate_stress_pa)
                            ** sn_slope
                        )
                    )
                location_damage.append(
                    damage * lifetime_seconds / durations_s[state_index, turbine_index]
                )
            by_state[state_index, turbine_index] = max(location_damage, default=0.0)
    return FatigueAuditResult(
        miner_damage_by_turbine=np.sum(by_state * probabilities[:, None], axis=0),
        miner_damage_by_state=by_state,
    )
