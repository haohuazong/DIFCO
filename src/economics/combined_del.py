"""Monotone, common-reference combined-DEL economic screening."""
from __future__ import annotations

import math
from dataclasses import replace

import torch
from torch import Tensor

from .config import EconomicParameters
from .lcoe import capital_recovery_factor, harrison_lcoe
from .types import EconomicResult


def combined_del_screening_lcoe(energy_mwh: Tensor, cable_m: Tensor,
        combined_del_pa: Tensor, reference_del_pa: float,
        parameters: EconomicParameters, sn_slope: float = 10.) -> EconomicResult:
    """Screening only: common scalar reference, no inferred physical remaining life.

    Uses (mean-realization DEL / common baseline maximum)**m. The 20-year
    upper clip removes any additional load benefit below the reference.
    """
    if (not math.isfinite(reference_del_pa) or reference_del_pa <= 0
            or not math.isfinite(sn_slope) or sn_slope <= 0):
        raise ValueError('Positive finite scalar DEL reference and exponent required')
    if combined_del_pa.shape != energy_mwh.shape or bool((combined_del_pa <= 0).any()):
        raise ValueError('Positive combined DEL required for every turbine')
    if not bool(torch.isfinite(combined_del_pa).all()):
        raise ValueError('Nonfinite combined DEL')
    base = harrison_lcoe(energy_mwh, cable_m, parameters)
    ratio = (combined_del_pa / reference_del_pa).pow(sn_slope)
    horizon = (parameters.design_life_years / ratio).clamp(
        parameters.screening_minimum_lifetime_years, parameters.design_life_years)
    nominal = torch.full_like(horizon, parameters.design_life_years)
    charge = parameters.fixed_charge_rate_per_year * (
        capital_recovery_factor(parameters.real_discount_rate, horizon)
        / capital_recovery_factor(parameters.real_discount_rate, nominal))
    annual_capital = base.total_capex_usd * charge.mean()
    annual_cost = annual_capital + base.operation_maintenance_usd_per_year
    return replace(base, objective='screening_lifetime_lcoe',
        lcoe_usd_per_mwh=annual_cost / base.net_aep_mwh_per_year,
        annualised_capital_usd_per_year=annual_capital,
        annual_cost_usd_per_year=annual_cost,
        screening_lifetime_years_by_turbine=horizon,
        screening_load_ratio_by_turbine=ratio,
        effective_fixed_charge_rate_by_turbine=charge)
