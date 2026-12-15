"""Acceptance checks against the installed public interface."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from difco import resolve, run
from difco import surrogate
from difco.cable.config import CableConstraintParameters
from difco.cable import objective as cable_objective
from difco.core.empirical_sets import empirical_coefficients
from difco.farm import Farm, climate
from difco.shared import asset
from difco.postpro.io import load_layout_csv, load_site_polygon_csv


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("example", ["calibration", "toy-aep"])
@pytest.mark.parametrize("available,expected", [(True, "cuda"), (False, "cpu")])
def test_device_selection(example, available, expected, monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    assert resolve(example)["device"] == expected
    config = tmp_path / "device.yaml"
    config.write_text("device: cpu\n")
    assert resolve(example, config)["device"] == "cpu"
    assert resolve(example, config, device="cuda:1")["device"] == "cuda:1"
    if not available:
        with pytest.raises(ValueError, match="CUDA is unavailable"):
            run(example, device="cuda", output=tmp_path)


@pytest.mark.parametrize("task", ["layout-only", "yaw-only", "co-design"])
@pytest.mark.parametrize("objective", ["aep", "fixed-life-lcoe", "variable-life-lcoe"])
@pytest.mark.parametrize(
    "cable,load", [("off", "off"), ("100%", "off"), ("off", "100%"), ("100%", "100%")]
)
def test_design_options(task, objective, cable, load, tmp_path, single_state):
    options = dict(
        wind=single_state,
        updates=1,
        objective=objective,
        task=task,
        cable_cap=cable,
        load_cap=load,
        output=str(tmp_path),
    )
    path = run("toy-aep", **options)
    metrics = json.loads((path / "summary.json").read_text())
    assert metrics["update"] == 1 and metrics["aep_mwh"] > 0
    assert (metrics["cable_cap_m"] is None) == (cable == "off")
    assert (metrics["load_cap_pa"] is None) == (load == "off")
    if load != "off":
        assert metrics["load_cap_pa"] == metrics["baseline_max_combined_del_pa"]
    if task == "layout-only":
        assert all(float(row["yaw_rad"]) == 0 for row in read_rows(path / "yaw.csv"))
    if task == "yaw-only":
        coords = lambda rows: [(float(r["x_m"]), float(r["y_m"])) for r in rows]
        np.testing.assert_array_equal(
            coords(read_rows(path / "layout.csv")),
            coords(read_rows(asset(resolve("toy-aep")["layout"]))),
        )


def test_full_climate():
    settings = resolve("toy-aep", wind_rose="realistic_360")
    assert len(read_rows(asset("@wind_rose/realistic_360_weibull_sectors.csv"))) * 3 == 1080
    ids, states = climate(settings)
    assert len(set(ids)) == len(states) == 900
    assert len({s.direction_from_deg for s in states}) == 360
    assert all(s.reference_power_mw > 0 for s in states)
    assert sum(s.probability for s in states) == pytest.approx(0.917385988005819, abs=1e-12)


@pytest.mark.parametrize("farm,count", [("toy_4x5",20), ("horns_rev",80)])
@pytest.mark.parametrize("rose", ["uniform_36","uniform_360","realistic_36","realistic_360"])
def test_layout_and_rose(farm, count, rose):
    settings = resolve("toy-aep", farm=farm, wind_rose=rose)
    assert asset(f"@wind_rose/{rose}.csv") == asset(settings["wind"])
    _, xy = load_layout_csv(asset(settings["layout"]))
    _, site = load_site_polygon_csv(asset(settings["site"]))
    assert len(xy) == count and site.signed_margin_m(xy).min() >= -1e-9
    if farm == "toy_4x5":
        np.testing.assert_array_equal(site.vertices_m, xy[[0,4,19,15]])
    ids, states = climate(settings)
    n = int(rose.split("_")[-1])
    assert len(set(ids)) == len(states) and len({s.direction_from_deg for s in states}) == n
    if rose.startswith("uniform"):
        assert all(s.speed_mps == 8 and s.turbulence_intensity == .077 and s.probability == 1/n for s in states)
    else:
        assert len(states) == (89 if n == 36 else 900)
        assert 0 < sum(s.probability for s in states) < 1


@pytest.mark.parametrize("directions", [36, 360])
def test_sector_csv_in_flat_wind_folder(directions):
    rose = f"realistic_{directions}"
    sector_csv = f"@wind_rose/{rose}_weibull_sectors.csv"
    assert asset(f"@wind_rose/sectors/{rose}.csv") == asset(sector_csv)
    ids, _ = climate(resolve("toy-aep", wind=sector_csv, wind_format="weibull"))
    _, stored = climate(resolve("toy-aep", wind_rose=rose))
    assert len(ids) == len(stored)


def test_forward_skips_optimizer_and_optional_models(tmp_path, monkeypatch, single_state):
    def unexpected(*args, **kwargs):
        raise AssertionError("AEP-only forward evaluation invoked an optional model or optimizer")
    for path in ("difco.farm.compute_mst", "difco.farm.build_cable_objective",
                 "difco.farm.FrozenDelNetwork", "torch.optim.Adam"):
        monkeypatch.setattr(path, unexpected)
    assert resolve("forward") == resolve("single-prediction")
    folder = run("single-prediction", wind=single_state, output=tmp_path)
    assert folder == tmp_path / "01_single_prediction"
    summary = json.loads((folder/"summary.json").read_text())
    assert summary["update"] == 0 and summary["aep_mwh"] > 0
    assert summary["exact_mst_m"] is None and summary["load_model"] == "off"
    assert all(float(r["yaw_rad"]) == 0 for r in read_rows(folder/"yaw.csv"))
    _, actual = load_layout_csv(folder/"layout.csv")
    _, original = load_layout_csv(asset(resolve("forward")["layout"]))
    torch.testing.assert_close(actual, original, atol=0, rtol=0)
    repeated = run("forward", wind=single_state, output=tmp_path)
    assert repeated == tmp_path / "01_single_prediction-2"
    assert (folder / "summary.json").is_file()


@pytest.fixture
def single_state(tmp_path):
    path = tmp_path/"wind.csv"
    path.write_text("state_id,direction_from_deg,speed_mps,probability,turbulence_intensity\nwest,270,8,1,.077\n")
    return path


@pytest.mark.parametrize(("case", "script"), [
    ("single-prediction", "01_single_prediction"),
    ("calibration", "02_wake_parameter_tuning"),
    ("toy-aep", "03_toy_aep_co_design"),
    ("horns-rev-capped", "04_horns_rev_aep_capped"),
    ("horns-rev-lcoe", "05_horns_rev_lcoe_variable"),
])
def test_case_output_matches_script(case, script, tmp_path, monkeypatch):
    assert Path(__file__).with_name(f"{script}.py").is_file()
    module = "calibration" if case == "calibration" else "farm"
    monkeypatch.setattr(f"difco.{module}.execute", lambda settings, folder: {})
    folder = run(case, output=tmp_path)
    assert folder == tmp_path / script
    assert (folder / "settings.json").is_file()
    assert (folder / "summary.json").is_file()


def test_parameter_fit(tmp_path):
    # Small layout/observation subset exercises ranking, selective updates and reuse.
    settings = resolve("calibration")
    observations = read_rows(asset(settings["observations"]))
    assert len(observations) == 67 and set(observations[0]) == {
        "direction_from_deg",
        "efficiency",
    }
    sub = tmp_path / "observations.csv"
    with sub.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(observations[0]))
        writer.writeheader()
        writer.writerows(observations[:3])
    folder = run(
        "calibration",
        updates=1,
        observations=str(sub),
        layout="@farm_layout/toy_4x5/layout.csv",
        output=str(tmp_path),
    )
    values = json.loads((folder / "coefficients.json").read_text())
    sens = json.loads((folder / "sensitivities.json").read_text())
    assert len(sens) == 16
    original = empirical_coefficients("set_legacy")
    assert {k for k, v in values.items() if v != original[k]} == set(
        sorted(sens, key=lambda k: -abs(sens[k]))[:5]
    )
    assert all(0.5 <= v / original[k] <= 1.5 for k, v in values.items())


def test_cable_loads_weights_from_model_pt(tmp_path, monkeypatch):
    bundled = cable_objective.CABLE_NEURAL_NETWORK_ROOT / "model.pt"
    checkpoint = torch.load(bundled, map_location="cpu", weights_only=True)
    state = checkpoint["model_state_dict"]
    name = next(key for key, tensor in state.items() if tensor.is_floating_point())
    state[name] = state[name] + 1
    torch.save(checkpoint, tmp_path / "model.pt")

    monkeypatch.setattr(cable_objective, "CABLE_NEURAL_NETWORK_ROOT", tmp_path)
    objective, _ = cable_objective.build_cable_objective(
        CableConstraintParameters(backend="gnn"), 80.0, torch.device("cpu")
    )
    torch.testing.assert_close(objective.surrogate.model.state_dict()[name], state[name].double())


def test_del_loads_edited_turbine_and_checkpoint(tmp_path, monkeypatch):
    settings = resolve("toy-aep", load_cap="100%")
    data = yaml.safe_load(asset(settings["turbine"]).read_text(encoding="utf8"))
    operating = data["operating"]
    index = operating["wind_speed_m_s"].index(8.0)
    operating["rotor_speed_rpm"][index] = 15.0
    turbine = tmp_path / "edited.yaml"
    turbine.write_text(yaml.safe_dump(data), encoding="utf8")

    saved = torch.load(surrogate.REGISTRY / "model.pt", map_location="cpu", weights_only=True)
    state = saved["network"]
    key = next(name for name, tensor in state.items() if tensor.is_floating_point())
    state[key] = state[key] + 0.001
    torch.save({"network": state, "scaler": saved["scaler"]}, tmp_path / "model.pt")
    monkeypatch.setattr(surrogate, "REGISTRY", tmp_path)

    farm = Farm(resolve("toy-aep", load_cap="100%", turbine=turbine))
    assert farm.load_model == "neural"
    rpm, _ = farm.load.schedule.evaluate(torch.tensor(8.0, dtype=torch.float64))
    assert rpm.item() == pytest.approx(15.0)
    torch.testing.assert_close(farm.load.network.state_dict()[key].cpu(), state[key].double())


@pytest.mark.parametrize("backend", ["gnn", "smooth-mst"])
def test_cable_gradient(backend):
    f = Farm(resolve("toy-aep", cable_cap="100%", cable_model=backend))
    xy = f.xy.detach().requires_grad_()
    vector = torch.linspace(-1.0, 1.0, xy.numel(), dtype=xy.dtype, device=xy.device).reshape_as(xy)
    directional = (torch.autograd.grad(f.cable_m(xy), xy)[0] * vector).sum()
    step = 0.001
    fd = (f.cable_m(xy + step * vector) - f.cable_m(xy - step * vector)) / (2 * step)
    torch.testing.assert_close(directional, fd, atol=1e-5, rtol=1e-4)


def test_uniform_analytical_load_cap(tmp_path, single_state):
    folder = run(
        "toy-aep",
        wind=single_state,
        inflow="uniform",
        objective="aep",
        task="yaw-only",
        cable_cap="off",
        load_cap="100%",
        updates=1,
        output=str(tmp_path),
    )
    result = json.loads((folder / "summary.json").read_text())
    assert result["load_model"] == "analytical" and result["max_combined_del_mpa"] > 0


def test_infeasible_fixed_layout(tmp_path, single_state):
    with pytest.raises(ValueError, match="fixed layout"):
        run(
            "toy-aep",
            wind=single_state,
            task="yaw-only",
            cable_cap="1",
            output=str(tmp_path),
        )


def test_objective_and_cap_override_precedence(tmp_path):
    config = tmp_path / "settings.yaml"
    config.write_text("objective: aep\ncable_cap: 95%\nload_cap: 110%\n")
    settings = resolve("toy-aep", config, cable_cap="off")
    assert (settings["objective"],settings["cable_cap"],settings["load_cap"]) == ("aep","off","110%")
    from difco.farm import cap
    assert cap("95%", 200, 1) == 190
    assert cap("12.5", 1, 1e6) == 12_500_000
    assert cap("off", 1, 1) is None


def test_load_and_power_directional_derivatives():
    torch.set_num_threads(2)
    farm = Farm(resolve("toy-aep", load_cap="100%", cable_cap="100%"))
    assert farm.load_model == "neural"
    xy = farm.xy.clone().requires_grad_()
    yaw = torch.linspace(-0.1, 0.1, len(xy), dtype=xy.dtype, device=xy.device).requires_grad_()
    direction = torch.linspace(-1, 1, len(xy), dtype=xy.dtype, device=xy.device)
    def metrics(angles):
        return farm.statistics(xy,angles[None],0).sum(dim=1)
    baseline = metrics(yaw)
    step = 1.e-5
    fd = (metrics(yaw+step*direction) - metrics(yaw-step*direction))/(2*step)
    for i in range(2):
        gradient = torch.autograd.grad(baseline[i],yaw,retain_graph=True)[0]
        torch.testing.assert_close(gradient.dot(direction),fd[i],rtol=2e-4,atol=1e-5)


@pytest.mark.parametrize("name", ["calibration","toy-aep","horns-rev-capped","horns-rev-lcoe"])
def test_default_budget(name):
    assert resolve(name)["updates"] == 400


def test_selector_overrides_replace_earlier_custom_paths(tmp_path):
    config = tmp_path / "custom.yaml"
    config.write_text("layout: external_layout.csv\nwind: external_wind.csv\nload_cap: 110%\n")
    settings = resolve("toy-aep", config, farm="horns_rev", wind_rose="realistic_36")
    assert settings["layout"] == "@farm_layout/horns_rev/layout.csv"
    assert settings["wind"] == "@wind_rose/realistic_36_three_speed.csv"
    assert settings["load_cap"] == "110%"


def test_full_horns_rev_configuration():
    full = resolve("horns-rev")
    assert full["objective"] == "variable-life-lcoe"
    assert (full["farm"], full["wind_rose"], full["updates"]) == ("horns_rev", "realistic_360", 400)
    reduced = resolve("horns-rev", quick=True, load_cap="100%", cable_cap="off", objective="aep")
    assert (reduced["wind_rose"], reduced["updates"]) == ("realistic_36", 2)
    assert (reduced["objective"], reduced["load_cap"], reduced["cable_cap"]) == ("aep", "100%", "off")
    assert resolve("horns-rev", quick=True, updates=5)["updates"] == 5


def test_named_examples_and_baseline():
    capped = resolve("horns-rev-capped")
    assert (capped["objective"], capped["cable_cap"], capped["load_cap"]) == ("aep", "100%", "100%")
    variable = resolve("horns-rev-lcoe")
    assert (variable["objective"], variable["cable_cap"], variable["load_cap"]) == ("variable-life-lcoe", "off", "off")
    assert resolve("single-prediction", updates=5)["updates"] == 0
    baseline = resolve("horns-rev-lcoe", case="S0", updates=5)
    assert (baseline["objective"], baseline["updates"]) == ("aep", 0)
    for removed in ("S1", "S2", "S3", "S4", "S5"):
        with pytest.raises(ValueError, match="Set objective"):
            resolve("horns-rev", case=removed)
