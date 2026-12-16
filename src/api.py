"""Configure and run the DIFCO examples."""

from importlib import import_module
from itertools import count
from pathlib import Path
import sys

import torch
import yaml
from .shared import WIND_ROSE_FILES, save_json

from . import configs

CONFIGS = Path(configs.__file__).resolve().parent
FARMS = ("toy_4x5", "horns_rev")
ROSES = tuple(WIND_ROSE_FILES)
MODULES = {
    "calibration": "calibration",
    "single-prediction": "farm",
    "forward": "farm",
    "toy-aep": "farm",
    "horns-rev": "farm",
    "horns-rev-capped": "farm",
    "horns-rev-lcoe": "farm",
}
RESULT_FOLDERS = {
    "single-prediction": "01_single_prediction",
    "calibration": "02_wake_parameter_tuning",
    "toy-aep": "03_toy_aep_co_design",
    "horns-rev-capped": "04_horns_rev_aep_capped",
    "horns-rev-lcoe": "05_horns_rev_lcoe_variable",
    "horns-rev": "horns-rev",
}


def _default_results_root() -> Path:
    cwd = Path.cwd()
    # Locate the checkout for CLI calls, directly invoked example scripts,
    # and editable installs. A standalone installation uses the caller's cwd.
    candidates = [cwd, *cwd.parents]
    if sys.argv and sys.argv[0]:
        candidates.append(Path(sys.argv[0]).resolve().parent.parent)
    candidates.append(CONFIGS.parent)
    for root in candidates:
        if (root / "pyproject.toml").is_file() and (root / "configs/horns-rev.yaml").is_file():
            return root / "results"
    return cwd / "results"


def resolve(
    example: str,
    config: str | Path | None = None,
    quick: bool = False,
    **overrides: object,
) -> dict:
    """Merge shared defaults, example settings, custom YAML, then explicit overrides."""
    if example not in MODULES:
        raise ValueError(f"Choose an example from {list(MODULES)}")
    is_farm = MODULES[example] == "farm"
    if example == "forward":
        example = "single-prediction"
    preset = yaml.safe_load((CONFIGS / f"{example}.yaml").read_text(encoding="utf8"))
    settings = yaml.safe_load((CONFIGS / "farm_defaults.yaml").read_text(encoding="utf8")) if is_farm else preset.copy()
    if quick:
        if example != "horns-rev":
            raise ValueError("--quick applies to horns-rev")
        preset.update(wind_rose="realistic_36", updates=2)
    user = {}
    if config:
        file = Path(config).resolve()
        user = yaml.safe_load(file.read_text(encoding="utf8")) or {}
        if not isinstance(user, dict):
            raise ValueError("Configuration must be a YAML mapping of option names to values")
        for field in ("site", "layout", "wind", "turbine", "coefficients", "observations"):
            if user.get(field) and not str(user[field]).startswith("@"):
                user[field] = str(file.parent / user[field])
    # Expand selectors within each layer so later selections replace paths
    # from earlier layers and explicit fields within the same layer win.
    layers = [settings.copy(), preset, user, overrides] if is_farm else [user, overrides]
    for mapping in layers:
        if is_farm:
            if "farm" in mapping:
                farm = mapping["farm"]
                if farm not in FARMS:
                    raise ValueError(f"Choose farm from {FARMS}")
                settings.update(layout=f"@farm_layout/{farm}/layout.csv", site=f"@farm_layout/{farm}/site.csv")
            if "wind_rose" in mapping:
                rose = mapping["wind_rose"]
                if rose not in ROSES:
                    raise ValueError(f"Choose wind_rose from {ROSES}")
                settings.update(wind=WIND_ROSE_FILES[rose], wind_format="states")
            if "case" in mapping:
                if mapping["case"] != "S0":
                    raise ValueError("Set objective, cable_cap and load_cap explicitly, or use S0 for baseline evaluation.")
                settings.update(case="S0", objective="aep", cable_cap="off", load_cap="off")
        unknown = mapping.keys() - settings.keys()
        if unknown:
            raise ValueError(f"Unknown {example} options: {sorted(unknown)}")
        if is_farm and "economics" in mapping:
            if not isinstance(mapping["economics"], dict):
                raise ValueError("economics must be a mapping of economic parameter names to values")
            mapping = {**mapping, "economics": {**settings["economics"], **mapping["economics"]}}
        settings.update({k: str(v) if isinstance(v, Path) else v for k, v in mapping.items()})
    if is_farm:
        if not isinstance(settings["audit"], bool):
            raise ValueError("audit must be true or false")
        choices = {
            "task": ("layout-only", "yaw-only", "co-design"),
            "objective": ("aep", "fixed-life-lcoe", "variable-life-lcoe"),
            "wind_format": ("weibull", "states"),
            "inflow": ("power-law", "uniform"),
            "cable_model": ("gnn", "smooth-mst"),
            "load_model": ("auto", "neural", "analytical"),
        }
        for field, allowed in choices.items():
            if settings[field] not in allowed:
                raise ValueError(f"{field} must be one of {allowed}")
    count = settings["convection_iterations"]
    if count is not None and (type(count) is not int or count < 0):
        raise ValueError("convection_iterations must be null or a non-negative integer")
    if not isinstance(settings.get("updates", 0), int):
        raise ValueError("updates must be an integer")
    for name in ("threads", "batch_size", "penalty_interval"):
        if name in settings and (
            not isinstance(settings[name], int) or settings[name] < 1
        ):
            raise ValueError(f"{name} must be a positive integer")
    if settings.get("updates", 0) < 0:
        raise ValueError("updates must be nonnegative")
    if example == "single-prediction" or settings.get("case") == "S0":
        settings["updates"] = 0
    if settings["device"] == "auto":
        settings["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    if settings["output"] is None:
        settings["output"] = str(_default_results_root())
    return settings


def run(
    example: str,
    config: str | Path | None = None,
    quick: bool = False,
    **overrides: object,
) -> Path:
    """Run an example and return the new directory containing its settings and results."""
    if example == "forward":
        example = "single-prediction"
    settings = resolve(example, config, quick=quick, **overrides)
    if torch.device(settings["device"]).type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use a CUDA-enabled PyTorch installation and GPU, or select --device cpu.")
    module = import_module("." + MODULES[example], __package__)
    root = Path(settings["output"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    case_name = RESULT_FOLDERS[example]
    for number in count(1):
        folder = root / (case_name if number == 1 else f"{case_name}-{number}")
        try:
            folder.mkdir()
            break
        except FileExistsError:
            continue
    save_json(folder / "settings.json", settings)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(settings["threads"])
        summary = module.execute(settings, folder)
        save_json(folder / "summary.json", summary)
    finally:
        torch.set_num_threads(threads)
    return folder
