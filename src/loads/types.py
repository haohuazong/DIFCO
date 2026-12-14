"""Typed outputs for differentiable fatigue calculations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from difco.core.types import BladePointResult

if TYPE_CHECKING:
    from torch import Tensor


@dataclass
class FatigueResult:
    """Differentiable V80 blade-root Miner-damage diagnostics."""

    damage_by_turbine: Tensor
    damage_by_state: Tensor
    state_probabilities: Tensor
    stress_history_pa_by_state: Tensor
    simulation_duration_s_by_state: Tensor
    blade_point_results: list[BladePointResult]
    bem_results: list[BEMResult] = field(default_factory=list)
    periodic_stress_pa_by_state: Tensor | None = None
    flapwise_periodic_stress_pa_by_state: Tensor | None = None
    edgewise_periodic_stress_pa_by_state: Tensor | None = None
    flapwise_damage_by_turbine: Tensor | None = None
    flapwise_damage_by_state: Tensor | None = None
    edgewise_damage_by_turbine: Tensor | None = None
    edgewise_damage_by_state: Tensor | None = None
    combined_del_pa_by_turbine: Tensor | None = None
    flapwise_del_pa_by_turbine: Tensor | None = None
    edgewise_del_pa_by_turbine: Tensor | None = None
    detached_rainflow_damage_by_turbine: Tensor | None = None
    detached_rainflow_relative_error_by_turbine: Tensor | None = None
    sampling_convergence: dict[str, float] | None = None
    proxy_method: str = "harmonic_range_moment_v1"

    @property
    def maximum_damage(self) -> Tensor:
        return self.damage_by_turbine.max()

    @property
    def damage_proxy_by_turbine(self) -> Tensor:
        return self.damage_by_turbine

    @property
    def damage_proxy_by_state(self) -> Tensor:
        return self.damage_by_state

    @property
    def maximum_damage_proxy(self) -> Tensor:
        return self.maximum_damage


@dataclass
class BEMResult:
    """Rotor-resolved BEM diagnostics.

    Sectional arrays use ``[turbine, azimuth, radial, sample]``; integrated
    arrays use ``[turbine, azimuth, sample]``.
    """

    normal_force_n_per_m: Tensor
    tangential_force_n_per_m: Tensor
    axial_induction: Tensor
    tangential_induction: Tensor
    angle_of_attack_rad: Tensor
    lift_coefficient: Tensor
    drag_coefficient: Tensor
    relative_speed_mps: Tensor
    reynolds_number: Tensor
    flap_moment_nm: Tensor
    edge_aero_moment_nm: Tensor
    thrust_n: Tensor
    torque_nm: Tensor
    aerodynamic_power_w: Tensor
    electrical_power_w: Tensor
    rpm: Tensor
    pitch_rad: Tensor


@dataclass
class LoadStateHistories:
    """One state's stress channels [turbine,location,revolution,azimuth].

    Flatten only the last two axes for continuous rainflow; do not close or
    reset at revolution boundaries. This interface computes no fatigue metric.
    """

    combined_periodic_pa: Tensor
    flapwise_periodic_pa: Tensor
    edgewise_periodic_pa: Tensor
    duration_s: Tensor
    rpm: Tensor
    blade_points: BladePointResult
    bem_result: BEMResult
