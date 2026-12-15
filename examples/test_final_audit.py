"""Final-design audit checks through the public run and CLI entry points."""

import csv
from dataclasses import replace
import json
import sys

import numpy as np
import pytest
import torch
import yaml

from difco import resolve, run
from difco.cli import main
from difco.farm import Farm
from difco.loads.audit import audit_fatigue_result
from difco.loads.model import FatigueLoadModel
from difco.postpro.io import load_layout_csv


def test_audit_switch(tmp_path, monkeypatch, capsys):
    config = tmp_path / "settings.yaml"
    config.write_text("audit: true\n")
    assert resolve("horns-rev-capped")["audit"] is False
    assert resolve("horns-rev-capped", config)["audit"] is True
    for flags, expected in [(["--audit"], True), (["--config", str(config), "--no-audit"], False)]:
        monkeypatch.setattr(sys, "argv", ["difco", "run", "horns-rev-capped", "--show-config", *flags])
        main()
        assert yaml.safe_load(capsys.readouterr().out)["audit"] is expected
    with pytest.raises(ValueError, match="audit"):
        resolve("toy-aep", audit="false")


def test_default_skips_final_checks_even_with_caps(tmp_path, monkeypatch):
    wind = tmp_path / "wind.csv"
    wind.write_text("state_id,direction_from_deg,speed_mps,probability,turbulence_intensity\nw,270,8,1,.077\n")

    def unexpected(*args, **kwargs):
        raise AssertionError("Default run invoked a final audit")

    for name in ("compute_mst", "state_rainflow_dels_pa", "Farm.audit"):
        monkeypatch.setattr("difco.farm." + name, unexpected)
    folder = run("toy-aep", cable_cap="100%", load_cap="100%", wind=wind, updates=1, output=tmp_path)
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["exact_mst_m"] is None and summary["estimated_cable_m"] > 0
    assert not (folder / "audit.json").exists()


def test_audit_final_design_against_continuous_rainflow(tmp_path):
    layout = tmp_path / "layout.csv"
    layout.write_text("turbine_id,x_m,y_m\nT1,800,500\nT2,1360,500\n")
    wind = tmp_path / "wind.csv"
    wind.write_text("state_id,direction_from_deg,speed_mps,probability,turbulence_intensity\n"
                    "w,264,8,.25,.077\ne,84,8,.35,.077\n")
    options = dict(layout=layout, wind=wind, updates=1, audit=True, device="cpu", output=tmp_path)
    folder = run("toy-aep", **options)
    audit = json.loads((folder / "audit.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    ids, xy = load_layout_csv(folder / "layout.csv")
    with (folder / "yaw.csv").open(newline="") as stream:
        yaw = torch.tensor([float(row["yaw_rad"]) for row in csv.DictReader(stream)],
                           dtype=xy.dtype).reshape(2, 2)
    assert yaw.abs().max() > 0
    assert summary["load_model"] == "off" and summary["estimated_cable_m"] is None
    assert summary["exact_mst_m"] == audit["exact_mst_m"] == pytest.approx(float(torch.dist(*xy)))
    rows = audit["annual_rainflow_del_mpa"]
    assert [row["turbine_id"] for row in rows] == ids

    # Compare the state-wise audit to the existing full-climate counting routine.
    settings = resolve("toy-aep", **options)
    farm = Farm(settings)
    model = farm.analytical_load(settings)
    params = replace(model.parameters, probability_mode="absolute")
    reference = FatigueLoadModel(farm.wake, params, model.data)
    with torch.no_grad():
        histories = reference.evaluate_wind_rose(xy, yaw, farm.states)
        expected = audit_fatigue_result(
            histories, history_mode="continuous", sn_slope=params.sn_slope,
            ultimate_stress_pa=model.data.ultimate_stress_pa, safety_factor=params.safety_factor,
            lifetime_years=params.lifetime_years, reference_frequency_hz=params.del_reference_frequency_hz,
        )
    for key in ("combined", "flapwise", "edgewise"):
        by_turbine = getattr(expected, f"{key}_del_pa_by_turbine") / 1e6
        np.testing.assert_allclose([row[key] for row in rows], by_turbine, rtol=1e-10)
