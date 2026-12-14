"""Differentiable Harrison and screening lifetime-aware LCOE models."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from difco.core.types import WindRoseResult, WindState

from .config import EconomicParameters
from .types import EconomicResult


HOURS_PER_YEAR = 8_760.0


def validate_economic_parameters(parameters: EconomicParameters) -> None:
    """Reject non-physical or internally inconsistent economic inputs."""

    if parameters.objective not in {
        "aep",
        "harrison_lcoe",
        "screening_lifetime_lcoe",
    }:
        raise ValueError(f"Unknown economic objective: {parameters.objective}")
    positive = (
        parameters.fixed_charge_rate_per_year,
        parameters.design_life_years,
        parameters.real_discount_rate,
        parameters.turbine_rated_power_kw,
        parameters.screening_smooth_max_beta,
        parameters.screening_minimum_lifetime_years,
    )
    if any(not math.isfinite(value) or value <= 0.0 for value in positive):
        raise ValueError("Economic lifetime, rate, rating, and smoothing values must be positive.")
    costs = (
        parameters.operation_maintenance_usd_per_kw_year,
        parameters.turbine_capex_usd_per_kw,
        parameters.non_collection_bos_usd_per_kw,
        parameters.collection_cable_usd_per_m,
    )
    if any(not math.isfinite(value) or value < 0.0 for value in costs):
        raise ValueError("Economic cost coefficients must be finite and non-negative.")
    if not 0.0 <= parameters.non_wake_loss_fraction < 1.0:
        raise ValueError("non_wake_loss_fraction must lie in [0, 1).")
    if parameters.screening_minimum_lifetime_years > parameters.design_life_years:
        raise ValueError(
            "screening_minimum_lifetime_years cannot exceed design_life_years."
        )


def turbine_aep_mwh_per_year(
    wind_rose_result: WindRoseResult,
    wind_states: Sequence[WindState],
) -> Tensor:
    """Return gross annual electrical energy for each turbine.

    State probabilities remain absolute rather than being renormalised.  This
    preserves the zero-production probability outside the operating range in
    quadratures that intentionally retain only operating states.
    """

    if len(wind_states) != len(wind_rose_result.state_results):
        raise ValueError("One wind state is required for every farm result.")
    if not wind_states:
        raise ValueError("At least one wind state is required.")
    absolute = [result.turbine_power_mw for result in wind_rose_result.state_results]
    if all(value is not None for value in absolute):
        power = torch.stack(absolute)
        probabilities = power.new_tensor([state.probability for state in wind_states])
        if bool((probabilities < 0).any()):
            raise ValueError("Wind-state probabilities must be non-negative.")
        return (power * probabilities[:, None] * HOURS_PER_YEAR).sum(dim=0)
    if any(state.reference_power_mw is None for state in wind_states):
        raise ValueError(
            "Economic AEP requires reference_power_mw in every wind state."
        )
    power_fraction = torch.stack(
        [state_result.power_fraction for state_result in wind_rose_result.state_results]
    )
    dtype = power_fraction.dtype
    device = power_fraction.device
    probabilities = torch.as_tensor(
        [state.probability for state in wind_states], dtype=dtype, device=device
    )
    reference_power_mw = torch.as_tensor(
        [float(state.reference_power_mw) for state in wind_states],
        dtype=dtype,
        device=device,
    )
    if bool((probabilities < 0.0).any().detach()):
        raise ValueError("Wind-state probabilities must be non-negative.")
    return (
        power_fraction
        * probabilities[:, None]
        * reference_power_mw[:, None]
        * HOURS_PER_YEAR
    ).sum(dim=0)


def capital_recovery_factor(rate: float | Tensor, years: Tensor) -> Tensor:
    """Return the standard capital-recovery factor for a positive horizon."""

    if not isinstance(years, Tensor):
        years = torch.as_tensor(years, dtype=torch.float64)
    rate_tensor = torch.as_tensor(rate, dtype=years.dtype, device=years.device)
    if bool((years <= 0.0).any().detach()) or bool((rate_tensor <= 0.0).any().detach()):
        raise ValueError("Capital-recovery rate and horizon must be positive.")
    growth = torch.pow(1.0 + rate_tensor, years)
    return rate_tensor * growth / (growth - 1.0)


def _common_costs(
    turbine_count: int,
    collection_cable_length_m: Tensor,
    parameters: EconomicParameters,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    if turbine_count < 1:
        raise ValueError("turbine_count must be positive.")
    if collection_cable_length_m.ndim != 0:
        raise ValueError("collection_cable_length_m must be scalar.")
    if bool((collection_cable_length_m < 0.0).detach()):
        raise ValueError("collection_cable_length_m must be non-negative.")
    scale_kw = turbine_count * parameters.turbine_rated_power_kw
    turbine_capex = collection_cable_length_m.new_tensor(
        scale_kw * parameters.turbine_capex_usd_per_kw
    )
    non_collection_bos = collection_cable_length_m.new_tensor(
        scale_kw * parameters.non_collection_bos_usd_per_kw
    )
    cable_capex = (
        collection_cable_length_m * parameters.collection_cable_usd_per_m
    )
    total_capex = turbine_capex + non_collection_bos + cable_capex
    operation_maintenance = collection_cable_length_m.new_tensor(
        scale_kw * parameters.operation_maintenance_usd_per_kw_year
    )
    return (
        turbine_capex,
        non_collection_bos,
        cable_capex,
        total_capex,
        operation_maintenance,
    )


def harrison_lcoe(
    turbine_aep_mwh: Tensor,
    collection_cable_length_m: Tensor,
    parameters: EconomicParameters,
) -> EconomicResult:
    """Evaluate the Harrison-Atlas annualised fixed-life LCOE."""

    validate_economic_parameters(parameters)
    if turbine_aep_mwh.ndim != 1 or turbine_aep_mwh.numel() < 1:
        raise ValueError("turbine_aep_mwh must be a non-empty vector.")
    if bool((turbine_aep_mwh < 0.0).any().detach()):
        raise ValueError("Turbine AEP must be non-negative.")
    gross_aep = turbine_aep_mwh.sum()
    net_aep = gross_aep * (1.0 - parameters.non_wake_loss_fraction)
    if bool((net_aep <= 0.0).detach()):
        raise ValueError("Net AEP must be positive.")
    (
        turbine_capex,
        non_collection_bos,
        cable_capex,
        total_capex,
        operation_maintenance,
    ) = _common_costs(
        turbine_aep_mwh.numel(), collection_cable_length_m, parameters
    )
    annualised_capital = total_capex * parameters.fixed_charge_rate_per_year
    annual_cost = annualised_capital + operation_maintenance
    return EconomicResult(
        objective="harrison_lcoe",
        lcoe_usd_per_mwh=annual_cost / net_aep,
        gross_aep_mwh_per_year=gross_aep,
        net_aep_mwh_per_year=net_aep,
        turbine_aep_mwh_per_year=turbine_aep_mwh,
        total_capex_usd=total_capex,
        turbine_capex_usd=turbine_capex,
        non_collection_bos_usd=non_collection_bos,
        collection_cable_capex_usd=cable_capex,
        annualised_capital_usd_per_year=annualised_capital,
        operation_maintenance_usd_per_year=operation_maintenance,
        annual_cost_usd_per_year=annual_cost,
    )


def screening_lifetime_lcoe(
    turbine_aep_mwh: Tensor,
    collection_cable_length_m: Tensor,
    flapwise_del_pa: Tensor,
    edgewise_del_pa: Tensor,
    reference_flapwise_del_pa: Tensor | float,
    reference_edgewise_del_pa: Tensor | float,
    parameters: EconomicParameters,
    *,
    sn_slope: float,
) -> EconomicResult:
    """Evaluate a relative-load screening LCOE.

    This is not a certified remaining-life calculation.  It converts DEL
    ratios to a relative damage-rate index, shortens the capital-recovery
    horizon, and leaves all-in O&M unchanged so replacement costs are not
    counted twice.
    """

    validate_economic_parameters(parameters)
    if turbine_aep_mwh.ndim != 1 or turbine_aep_mwh.numel() < 1:
        raise ValueError("turbine_aep_mwh must be a non-empty vector.")
    expected = turbine_aep_mwh.shape
    if flapwise_del_pa.shape != expected or edgewise_del_pa.shape != expected:
        raise ValueError("DEL vectors must match turbine_aep_mwh.")
    if not math.isfinite(sn_slope) or sn_slope <= 0.0:
        raise ValueError("sn_slope must be positive.")
    reference_flap = torch.as_tensor(
        reference_flapwise_del_pa,
        dtype=turbine_aep_mwh.dtype,
        device=turbine_aep_mwh.device,
    )
    reference_edge = torch.as_tensor(
        reference_edgewise_del_pa,
        dtype=turbine_aep_mwh.dtype,
        device=turbine_aep_mwh.device,
    )
    if reference_flap.ndim != 0 or reference_edge.ndim != 0:
        raise ValueError("Reference DEL values must be scalar.")
    if bool((reference_flap <= 0.0).detach()) or bool(
        (reference_edge <= 0.0).detach()
    ):
        raise ValueError("Reference DEL values must be positive.")
    ratios = torch.stack(
        (
            (flapwise_del_pa / reference_flap).clamp_min(0.0).pow(sn_slope),
            (edgewise_del_pa / reference_edge).clamp_min(0.0).pow(sn_slope),
        ),
        dim=-1,
    )
    weights = torch.softmax(parameters.screening_smooth_max_beta * ratios, dim=-1)
    load_ratio = (weights * ratios).sum(dim=-1)
    lifetime = (
        parameters.design_life_years
        / load_ratio.clamp_min(torch.finfo(turbine_aep_mwh.dtype).eps)
    ).clamp(
        min=parameters.screening_minimum_lifetime_years,
        max=parameters.design_life_years,
    )
    design_life = turbine_aep_mwh.new_full(
        lifetime.shape, parameters.design_life_years
    )
    effective_fcr = parameters.fixed_charge_rate_per_year * (
        capital_recovery_factor(parameters.real_discount_rate, lifetime)
        / capital_recovery_factor(parameters.real_discount_rate, design_life)
    )
    (
        turbine_capex,
        non_collection_bos,
        cable_capex,
        total_capex,
        operation_maintenance,
    ) = _common_costs(
        turbine_aep_mwh.numel(), collection_cable_length_m, parameters
    )
    per_turbine_capex = total_capex / turbine_aep_mwh.numel()
    per_turbine_om = operation_maintenance / turbine_aep_mwh.numel()
    annualised_by_turbine = effective_fcr * per_turbine_capex
    annualised_capital = annualised_by_turbine.sum()
    annual_cost = annualised_capital + operation_maintenance
    gross_aep = turbine_aep_mwh.sum()
    net_aep = gross_aep * (1.0 - parameters.non_wake_loss_fraction)
    if bool((net_aep <= 0.0).detach()):
        raise ValueError("Net AEP must be positive.")
    return EconomicResult(
        objective="screening_lifetime_lcoe",
        lcoe_usd_per_mwh=annual_cost / net_aep,
        gross_aep_mwh_per_year=gross_aep,
        net_aep_mwh_per_year=net_aep,
        turbine_aep_mwh_per_year=turbine_aep_mwh,
        total_capex_usd=total_capex,
        turbine_capex_usd=turbine_capex,
        non_collection_bos_usd=non_collection_bos,
        collection_cable_capex_usd=cable_capex,
        annualised_capital_usd_per_year=annualised_capital,
        operation_maintenance_usd_per_year=operation_maintenance,
        annual_cost_usd_per_year=annual_cost,
        screening_lifetime_years_by_turbine=lifetime,
        screening_load_ratio_by_turbine=load_ratio,
        effective_fixed_charge_rate_by_turbine=effective_fcr,
    )


def evaluate_economics(
    wind_rose_result: WindRoseResult,
    wind_states: Sequence[WindState],
    collection_cable_length_m: Tensor,
    parameters: EconomicParameters,
    *,
    flapwise_del_pa: Tensor | None = None,
    edgewise_del_pa: Tensor | None = None,
    reference_flapwise_del_pa: Tensor | float | None = None,
    reference_edgewise_del_pa: Tensor | float | None = None,
    sn_slope: float | None = None,
) -> EconomicResult:
    """Evaluate the configured economic objective from model outputs."""

    turbine_aep = turbine_aep_mwh_per_year(wind_rose_result, wind_states)
    if parameters.objective == "harrison_lcoe":
        return harrison_lcoe(turbine_aep, collection_cable_length_m, parameters)
    if parameters.objective != "screening_lifetime_lcoe":
        raise ValueError("evaluate_economics requires an LCOE objective.")
    if any(
        value is None
        for value in (
            flapwise_del_pa,
            edgewise_del_pa,
            reference_flapwise_del_pa,
            reference_edgewise_del_pa,
            sn_slope,
        )
    ):
        raise ValueError("Screening lifetime LCOE requires both DEL channels and references.")
    assert flapwise_del_pa is not None
    assert edgewise_del_pa is not None
    assert reference_flapwise_del_pa is not None
    assert reference_edgewise_del_pa is not None
    assert sn_slope is not None
    return screening_lifetime_lcoe(
        turbine_aep,
        collection_cable_length_m,
        flapwise_del_pa,
        edgewise_del_pa,
        reference_flapwise_del_pa,
        reference_edgewise_del_pa,
        parameters,
        sn_slope=sn_slope,
    )
