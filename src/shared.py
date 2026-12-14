"""Runtime settings, output serialization and data paths."""

import csv
import json
from pathlib import Path

from .core.paths import DATA_ROOT

WIND_ROSE_FILES = {
    "realistic_36": "@wind_rose/realistic_36_three_speed.csv",
    "realistic_360": "@wind_rose/realistic_360_three_speed.csv",
    "uniform_36": "@wind_rose/uniform_36_one_speed.csv",
    "uniform_360": "@wind_rose/uniform_360_one_speed.csv",
}

# Previously saved settings can contain these explicit bundled paths.
_OLD_WIND_PATHS = {
    **{f"@wind_rose/{rose}.csv": path for rose, path in WIND_ROSE_FILES.items()},
    "@wind_rose/sectors/realistic_36.csv": "@wind_rose/realistic_36_weibull_sectors.csv",
    "@wind_rose/sectors/realistic_360.csv": "@wind_rose/realistic_360_weibull_sectors.csv",
}


def asset(value: str | Path) -> Path:
    name = str(value)
    name = _OLD_WIND_PATHS.get(name, name)
    return DATA_ROOT / name[1:] if name.startswith("@") else Path(name)


def save_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def save_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def coefficients(config: dict) -> dict:
    from .core.empirical_sets import empirical_coefficients

    if not config.get("coefficients"):
        return {}
    values = json.loads(asset(config["coefficients"]).read_text())
    if values.keys() != empirical_coefficients("set_legacy").keys():
        raise ValueError("Expected the complete coefficient mapping from calibration.")
    return values
