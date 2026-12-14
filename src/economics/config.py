"""Configuration for differentiable wind-farm economic objectives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias


EconomicObjective: TypeAlias = Literal[
    "aep",
    "harrison_lcoe",
    "screening_lifetime_lcoe",
]


@dataclass(frozen=True)
class EconomicParameters:
    """Economic assumptions used by the optimisation inner loop.

    Monetary values reproduce the values reported by Harrison-Atlas et al.
    (2024).  The source does not state a common inflation base year, so the
    implementation deliberately labels them as source-reported USD rather
    than converting or escalating them.
    """

    objective: EconomicObjective = "aep"
    non_wake_loss_fraction: float = 0.088
    fixed_charge_rate_per_year: float = 0.063
    design_life_years: float = 20.0
    real_discount_rate: float = 0.05
    operation_maintenance_usd_per_kw_year: float = 37.0
    turbine_capex_usd_per_kw: float = 1_229.11
    non_collection_bos_usd_per_kw: float = 324.98
    collection_cable_usd_per_m: float = 147.93
    turbine_rated_power_kw: float = 2_000.0
    screening_smooth_max_beta: float = 20.0
    screening_minimum_lifetime_years: float = 1.0
