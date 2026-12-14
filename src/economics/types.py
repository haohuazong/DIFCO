"""Typed differentiable outputs for wind-farm economic objectives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class EconomicResult:
    """Economic objective and its auditable component decomposition."""

    objective: str
    lcoe_usd_per_mwh: Tensor
    gross_aep_mwh_per_year: Tensor
    net_aep_mwh_per_year: Tensor
    turbine_aep_mwh_per_year: Tensor
    total_capex_usd: Tensor
    turbine_capex_usd: Tensor
    non_collection_bos_usd: Tensor
    collection_cable_capex_usd: Tensor
    annualised_capital_usd_per_year: Tensor
    operation_maintenance_usd_per_year: Tensor
    annual_cost_usd_per_year: Tensor
    screening_lifetime_years_by_turbine: Tensor | None = None
    screening_load_ratio_by_turbine: Tensor | None = None
    effective_fixed_charge_rate_by_turbine: Tensor | None = None
