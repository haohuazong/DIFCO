"""Hub-referenced vertical mean inflow for rotor and blade sampling."""

from __future__ import annotations

import math
from pathlib import Path

import yaml
from torch import Tensor


def turbine_hub_height_m(turbine_yaml: str | Path) -> float:
    """Read a positive hub height in metres from the selected WindIO turbine."""
    path = Path(turbine_yaml).expanduser().resolve()
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        height = float(document["assembly"]["hub_height"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid hub height in turbine YAML: {path}") from error
    if not math.isfinite(height) or height <= 0.0:
        raise ValueError(f"Hub height must be finite and positive: {path}")
    return height


def power_law_speed(
    hub_speed_mps: Tensor,
    z_offset_m: Tensor,
    hub_height_m: float,
    shear_exponent: float,
) -> Tensor:
    """Return U_h ((H+z)/H)^alpha for height offsets relative to the hub."""
    absolute_height_m = hub_height_m + z_offset_m
    if bool((absolute_height_m <= 0.0).any().detach()):
        raise ValueError("Power-law sample height must be above ground.")
    return hub_speed_mps * (absolute_height_m / hub_height_m).pow(shear_exponent)
