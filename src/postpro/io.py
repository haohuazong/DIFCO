"""CSV input and output helpers for reproducible optimisation runs."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import torch
from torch import Tensor

from difco.core.types import WindState
from difco.geometry.site import ConvexPolygonSite


def _read_rows(path: Path, required_fields: tuple[str, ...]) -> list[dict[str, str]]:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"CSV input not found: {resolved}")
    with resolved.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = tuple(reader.fieldnames or ())
        missing = [name for name in required_fields if name not in fields]
        if missing:
            raise ValueError(f"{resolved.name} is missing columns: {', '.join(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{resolved.name} must contain at least one data row.")
    return rows


def _finite_float(value: str, field: str, path: Path, row_number: int) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{path.name} row {row_number}: {field} must be numeric."
        ) from error
    if not math.isfinite(parsed):
        raise ValueError(f"{path.name} row {row_number}: {field} must be finite.")
    return parsed


def load_layout_csv(path: Path) -> tuple[list[str], Tensor]:
    """Load turbine identifiers and map coordinates as ``torch.float64``."""

    path = Path(path)
    rows = _read_rows(path, ("turbine_id", "x_m", "y_m"))
    turbine_ids: list[str] = []
    coordinates: list[list[float]] = []
    for row_number, row in enumerate(rows, start=2):
        turbine_id = (row["turbine_id"] or "").strip()
        if not turbine_id:
            raise ValueError(f"{path.name} row {row_number}: turbine_id is required.")
        turbine_ids.append(turbine_id)
        coordinates.append(
            [
                _finite_float(row["x_m"], "x_m", path, row_number),
                _finite_float(row["y_m"], "y_m", path, row_number),
            ]
        )
    if len(set(turbine_ids)) != len(turbine_ids):
        raise ValueError(f"{path.name}: turbine_id values must be unique.")
    return turbine_ids, torch.tensor(coordinates, dtype=torch.float64)


def load_site_polygon_csv(path: Path) -> tuple[list[str], ConvexPolygonSite]:
    """Load a counter-clockwise convex permitted-site polygon."""

    path = Path(path)
    rows = _read_rows(path, ("vertex_id", "x_m", "y_m"))
    vertex_ids: list[str] = []
    coordinates: list[list[float]] = []
    for row_number, row in enumerate(rows, start=2):
        vertex_id = (row["vertex_id"] or "").strip()
        if not vertex_id:
            raise ValueError(f"{path.name} row {row_number}: vertex_id is required.")
        vertex_ids.append(vertex_id)
        coordinates.append(
            [
                _finite_float(row["x_m"], "x_m", path, row_number),
                _finite_float(row["y_m"], "y_m", path, row_number),
            ]
        )
    if len(set(vertex_ids)) != len(vertex_ids):
        raise ValueError(f"{path.name}: vertex_id values must be unique.")
    return vertex_ids, ConvexPolygonSite(
        torch.tensor(coordinates, dtype=torch.float64)
    )


def load_wind_rose_csv(
    path: Path,
    default_turbulence_intensity: float,
) -> tuple[list[str], list[WindState]]:
    """Load wind states, using the global turbulence value for blank cells."""

    if default_turbulence_intensity <= 0.0:
        raise ValueError("default_turbulence_intensity must be positive.")
    path = Path(path)
    rows = _read_rows(
        path,
        (
            "state_id",
            "direction_from_deg",
            "speed_mps",
            "probability",
            "turbulence_intensity",
        ),
    )
    state_ids: list[str] = []
    states: list[WindState] = []
    for row_number, row in enumerate(rows, start=2):
        state_id = (row["state_id"] or "").strip()
        if not state_id:
            raise ValueError(f"{path.name} row {row_number}: state_id is required.")
        speed = _finite_float(row["speed_mps"], "speed_mps", path, row_number)
        probability = _finite_float(
            row["probability"], "probability", path, row_number
        )
        raw_turbulence = (row["turbulence_intensity"] or "").strip()
        turbulence = (
            default_turbulence_intensity
            if not raw_turbulence
            else _finite_float(
                raw_turbulence, "turbulence_intensity", path, row_number
            )
        )
        if speed <= 0.0 or turbulence <= 0.0 or probability < 0.0:
            raise ValueError(
                f"{path.name} row {row_number}: speed and turbulence must be "
                "positive and probability must be non-negative."
            )
        state_ids.append(state_id)
        reference_power_raw = (
            row.get("reference_power_mw")
            or row.get("expected_electrical_power_mw")
        )
        reference_power = (
            _finite_float(
                reference_power_raw,
                "reference_power_mw",
                path,
                row_number,
            )
            if (reference_power_raw or "").strip()
            else None
        )
        if reference_power is not None and reference_power < 0.0:
            raise ValueError(
                f"{path.name} row {row_number}: reference power must be non-negative."
            )
        states.append(
            WindState(
                speed_mps=speed,
                direction_from_deg=_finite_float(
                    row["direction_from_deg"],
                    "direction_from_deg",
                    path,
                    row_number,
                ),
                turbulence_intensity=turbulence,
                probability=probability,
                reference_power_mw=reference_power,
            )
        )
    if len(set(state_ids)) != len(state_ids):
        raise ValueError(f"{path.name}: state_id values must be unique.")
    if sum(state.probability for state in states) <= 0.0:
        raise ValueError(f"{path.name}: wind-state probabilities must sum above zero.")
    return state_ids, states


def write_layout_csv(path: Path, turbine_ids: list[str], positions_m: Tensor) -> None:
    """Write a layout in the standard input-compatible format."""

    values = positions_m.detach().cpu().tolist()
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("turbine_id", "x_m", "y_m"))
        for turbine_id, (x_m, y_m) in zip(turbine_ids, values, strict=True):
            writer.writerow((turbine_id, f"{x_m:.16g}", f"{y_m:.16g}"))


def write_yaw_csv(
    path: Path,
    state_ids: list[str],
    turbine_ids: list[str],
    yaw_rad_by_state: Tensor,
) -> None:
    """Write final yaw angles in radians and degrees."""

    yaw = yaw_rad_by_state.detach().cpu()
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("state_id", "turbine_id", "yaw_rad", "yaw_deg"))
        for state_index, state_id in enumerate(state_ids):
            for turbine_index, turbine_id in enumerate(turbine_ids):
                value = float(yaw[state_index, turbine_index])
                writer.writerow(
                    (
                        state_id,
                        turbine_id,
                        f"{value:.16g}",
                        f"{math.degrees(value):.16g}",
                    )
                )
