"""Section 6.3 objective and constraint composition for direct layout/yaw design."""

from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import torch
from .cable.config import CableConstraintParameters
from .cable.objective import build_cable_objective
from .cable.exact import compute_mst
from .core.config import NumericalParameters, PhysicalParameters
from .core.wind_climate import (
    expand_weibull_sectors,
    load_tabulated_power_curve,
    load_weibull_sectors,
)
from .economics import EconomicParameters, harrison_lcoe
from .economics.combined_del import combined_del_variable_life_lcoe
from .loads.audit import state_rainflow_dels_pa
from .loads.config import LoadConstraintParameters
from .loads.model import FatigueLoadModel
from .postpro.io import (
    load_layout_csv,
    load_site_polygon_csv,
    load_wind_rose_csv,
    write_layout_csv,
    write_yaw_csv,
)
from .shared import asset, coefficients, save_json, save_rows
from .surrogate import FrozenDelNetwork
from .wake import DifferentiableFarmModel


def cap(value: object, baseline: float, unit_scale: float) -> float | None:
    """Parse a baseline percentage or an absolute limit in the public input units."""
    if value is None or value is False or str(value).lower() == "off":
        return None
    token = str(value).strip()
    limit = (
        float(token[:-1]) * baseline / 100
        if token.endswith("%")
        else float(token) * unit_scale
    )
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError(f"Expected a positive cap, got {value}")
    return limit


def climate(c: dict) -> tuple:
    path = asset(c["wind"])
    if c["wind_format"] == "states":
        ids, states = load_wind_rose_csv(path, 0.077)
        if sum(state.probability for state in states) > 1 + 1e-8:
            raise ValueError(
                "Absolute wind-state probabilities must sum to at most one."
            )
        return ids, states
    if c["wind_format"] != "weibull":
        raise ValueError("wind_format must be weibull or states")
    sectors = load_weibull_sectors(path)
    return expand_weibull_sectors(
        sectors,
        speed_order=3,
        match_power=True,
        power_curve=load_tabulated_power_curve(asset(c["turbine"])),
        operating_only=True,
    )


class Farm:
    """Evaluate annual turbine energy and tenth-power combined DEL with absolute weights."""

    def __init__(self, c: dict):
        self.ids, self.xy = load_layout_csv(asset(c["layout"]))
        self.xy = self.xy.to(c["device"])
        _, self.site = load_site_polygon_csv(asset(c["site"]))
        self.state_ids, self.states = climate(c)
        turbine = asset(c["turbine"])
        physics = PhysicalParameters.from_set(
            "set_legacy",
            inflow_profile=c["inflow"].replace("-", "_"),
            shear_exponent=c["shear"],
            tip_speed_ratio_mode="scheduled",
            tip_speed_ratio=8.469,
            thrust_curve_yaml=str(turbine),
            **coefficients(c),
        )
        numerical = NumericalParameters(smooth_convection_iterations=c["convection_iterations"])
        self.wake = DifferentiableFarmModel(physics, numerical)
        self.economics = EconomicParameters(**c["economics"])
        self.use_load = (
            cap(c["load_cap"], 1, 1) is not None
            or c["objective"] == "variable-life-lcoe"
        )
        self.use_cable = (
            cap(c["cable_cap"], 1, 1) is not None
            or c["objective"] != "aep"
        )
        self.cable = None
        if self.use_cable:
            backend = {"gnn": "selected_gnn", "smooth-mst": "smooth_mst"}[
                c["cable_model"]
            ]
            self.cable, _ = build_cable_objective(
                CableConstraintParameters(backend=backend),
                physics.rotor_diameter_m,
                self.xy.device,
            )
            self.cable.requires_grad_(False)
        self.load = None
        self.load_model = "off"
        if self.use_load:
            compatible = (
                physics.inflow_profile == "power_law"
                and physics.shear_exponent == 0.14
                and not c["coefficients"]
            )
            self.load_model = c["load_model"]
            if self.load_model == "auto":
                self.load_model = "neural" if compatible else "analytical"
            if self.load_model == "neural":
                if not compatible:
                    raise ValueError(
                        "Use analytical loads for the selected wake settings."
                    )
                self.load = FrozenDelNetwork(self.wake, c["device"])
            elif self.load_model == "analytical":
                self.load = self.analytical_load(c)
            else:
                raise ValueError("load_model must be auto, analytical or neural")

    def analytical_load(self, c: dict) -> FatigueLoadModel:
        settings = LoadConstraintParameters(
            enabled=True, reference_turbine_path=asset(c["turbine"]), turbulence_seed=c["seed"]
        )
        return FatigueLoadModel.from_config(self.wake, settings)

    @torch.no_grad()
    def audit(self, c: dict, xy: torch.Tensor, yaw: torch.Tensor) -> dict:
        """Audit the final coordinates and state-specific yaw at absolute climate weights."""
        length_m = compute_mst(xy.detach().cpu().numpy()).length_m
        model = self.load if self.load_model == "analytical" else self.analytical_load(c)
        slope = model.parameters.sn_slope
        moments = np.zeros((len(self.ids), 3), dtype=np.float64)
        for angles, state in zip(yaw, self.states):
            if state.probability > 0:
                dels_pa = state_rainflow_dels_pa(
                    model.state_histories(xy, angles, state), sn_slope=slope,
                    reference_frequency_hz=model.parameters.del_reference_frequency_hz,
                )
                moments += state.probability * (dels_pa / 1e6) ** slope
        annual_mpa = moments ** (1 / slope)
        return {
            "exact_mst_m": length_m,
            "annual_rainflow_del_mpa": [
                dict(turbine_id=turbine, combined=combined, flapwise=flap, edgewise=edge)
                for turbine, (combined, flap, edge) in zip(self.ids, annual_mpa)
            ],
        }

    def statistics(
        self, xy: torch.Tensor, angles: torch.Tensor, start: int
    ) -> torch.Tensor:
        total = xy.new_zeros((2, len(xy)))
        for index, yaw in enumerate(angles, start):
            state = self.states[index]
            if self.load_model == "neural":
                power, channels, _ = self.load.evaluate(self.wake, xy, yaw, state)
                combined = channels[:, 0]
            else:
                power = self.wake.evaluate(xy, yaw, state).turbine_power_mw
                combined = torch.zeros_like(power)
                if self.load_model == "analytical":
                    result = self.load.evaluate_wind_rose(
                        xy, yaw[None], [replace(state, probability=1.0)]
                    )
                    combined = result.combined_del_pa_by_turbine
            total = total + state.probability * torch.stack(
                (8760 * power, (combined / 1e7).pow(10))
            )
        return total

    def cable_m(self, xy: torch.Tensor) -> torch.Tensor:
        return (
            self.cable(xy).predicted_length_d * self.wake.physical.rotor_diameter_m
            if self.cable
            else xy.new_zeros(())
        )


def execute(c: dict, folder: Path) -> dict:
    if c["task"] not in ("co-design", "yaw-only", "layout-only"):
        raise ValueError("Unknown optimization task")
    if c["objective"] not in ("aep", "fixed-life-lcoe", "variable-life-lcoe"):
        raise ValueError("Unknown objective")
    for name in (
        "spacing_d",
        "yaw_bound_deg",
        "layout_lr_m",
        "yaw_lr",
        "penalty",
        "penalty_multiplier",
    ):
        if not math.isfinite(c[name]) or c[name] <= 0:
            raise ValueError(f"{name} must be positive")
    farm = Farm(c)
    xy = torch.nn.Parameter(farm.xy.clone(), requires_grad=c["task"] != "yaw-only")
    raw = torch.nn.Parameter(
        xy.new_zeros((len(farm.states), len(xy))),
        requires_grad=c["task"] != "layout-only",
    )
    bound = math.radians(c["yaw_bound_deg"])
    chunks = [
        slice(i, i + c["batch_size"]) for i in range(0, len(raw), c["batch_size"])
    ]

    @torch.no_grad()
    def annual():
        return sum(
            farm.statistics(xy, bound * raw[sl].tanh(), sl.start) for sl in chunks
        )

    baseline = annual()
    reference = float(baseline[1].max().pow(0.1) * 1e7)
    initial_cable = float(farm.cable_m(xy.detach()))
    cable_limit = cap(c["cable_cap"], initial_cable, 1)
    load_limit = cap(c["load_cap"], reference, 1e6)
    if (
        c["task"] == "yaw-only"
        and cable_limit is not None
        and initial_cable > cable_limit * (1 + 1e-12)
    ):
        raise ValueError("The fixed layout already exceeds the cable cap.")

    def assess(stats):
        energy = stats[0]
        del_pa = stats[1].clamp_min(1e-100).pow(0.1) * 1e7
        cable = farm.cable_m(xy)
        if c["objective"] == "aep":
            objective = -energy.sum()
        elif c["objective"] == "fixed-life-lcoe":
            objective = harrison_lcoe(energy, cable, farm.economics).lcoe_usd_per_mwh
        else:
            objective = combined_del_variable_life_lcoe(
                energy, cable, del_pa, reference, farm.economics
            ).lcoe_usd_per_mwh
        spacing = c["spacing_d"] * farm.wake.physical.rotor_diameter_m
        violations = [
            1 - torch.pdist(xy) / spacing,
            -farm.site.signed_margin_m(xy) / spacing,
        ]
        if cable_limit is not None:
            violations.append((cable / cable_limit - 1).reshape(1))
        if load_limit is not None:
            violations.append(del_pa / load_limit - 1)
        return objective, torch.cat(violations).relu(), cable, del_pa

    with torch.no_grad():
        original, violations, _, _ = assess(baseline)
        normalizer = float(original.abs())
        if normalizer <= 0 or not math.isfinite(normalizer):
            raise ValueError("Baseline objective must have a finite nonzero magnitude")
    multiplier = torch.zeros_like(violations)
    penalty = c["penalty"]
    budget = c["updates"]
    optimizer = None
    if budget:
        optimizer = torch.optim.Adam(
            [{"params": [xy], "lr": c["layout_lr_m"]}, {"params": [raw], "lr": c["yaw_lr"]}]
        )
    history = []
    for update in range(budget + 1):
        stats = (baseline if update == 0 else annual()).detach().requires_grad_(True)
        value, violations, cable, del_pa = assess(stats)
        residual = float(violations.detach().max())
        history.append(
            dict(
                update=update,
                objective=float(value.detach()),
                max_relative_violation=residual,
            )
        )
        if not all(math.isfinite(x) for x in history[-1].values()):
            raise FloatingPointError("Nonfinite objective or constraint")
        if update == budget or (
            update
            and c["tolerance"] > 0
            and residual <= c["tolerance"]
            and abs(history[-1]["objective"] - history[-2]["objective"]) / normalizer
            <= c["tolerance"]
        ):
            break
        optimizer.zero_grad()
        loss = (
            value / normalizer
            + multiplier.dot(violations)
            + 0.5 * penalty * violations.square().sum()
        )
        loss.backward()
        # Recompute each wind-state block for its vector-Jacobian product. This
        # keeps peak memory independent of the total number of wind states.
        for sl in chunks:
            block = farm.statistics(xy, bound * raw[sl].tanh(), sl.start)
            block.backward(stats.grad)
        for variable in (xy, raw):
            if variable.requires_grad and (
                variable.grad is None or not torch.isfinite(variable.grad).all()
            ):
                raise FloatingPointError("Nonfinite or missing design gradient")
        optimizer.step()
        if (update + 1) % c["penalty_interval"] == 0:
            multiplier += penalty * violations.detach()
            penalty *= c["penalty_multiplier"]

    write_layout_csv(folder / "layout.csv", farm.ids, xy)
    final_yaw = bound * raw.detach().tanh()
    write_yaw_csv(folder / "yaw.csv", farm.state_ids, farm.ids, final_yaw)
    save_rows(folder / "history.csv", history)
    per_turbine = [
        {
            "turbine_id": turbine,
            "aep_mwh": float(energy),
            **({"annual_combined_del_mpa": float(load) / 1e6} if farm.use_load else {}),
        }
        for turbine, energy, load in zip(farm.ids, stats[0].detach(), del_pa.detach())
    ]
    save_rows(folder / "turbines.csv", per_turbine)
    summary = {
        **history[-1],
        "objective_type": c["objective"],
        "states": len(raw),
        "operating_probability": sum(s.probability for s in farm.states),
        "aep_mwh": float(stats[0].detach().sum()),
        "load_model": farm.load_model,
        "max_combined_del_mpa": (
            float(del_pa.detach().max() / 1e6) if farm.use_load else None
        ),
        "baseline_max_combined_del_pa": reference if farm.use_load else None,
        "cable_cap_m": cable_limit,
        "load_cap_pa": load_limit,
        "estimated_cable_m": float(cable.detach()) if farm.use_cable else None,
        "exact_mst_m": None,
        "spacing_shortfall_m": float((c["spacing_d"] * farm.wake.physical.rotor_diameter_m - torch.pdist(xy.detach()).min()).relu()),
        "site_excursion_m": float((-farm.site.signed_margin_m(xy.detach()).min()).relu()),
        "cable_excess_m": max(0., float(cable.detach()) - cable_limit) if cable_limit is not None else None,
        "load_excess_mpa": max(0., float(del_pa.detach().max()) - load_limit)/1e6 if load_limit is not None else None,
    }
    if c["audit"]:
        # Preserve the completed solver outputs even if the optional audit fails.
        save_json(folder / "summary.json", summary)
        audit = farm.audit(c, xy.detach(), final_yaw)
        save_json(folder / "audit.json", audit)
        summary["exact_mst_m"] = audit["exact_mst_m"]
    return summary
