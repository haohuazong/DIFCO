"""Validated V80 aerodynamic data and differentiable operating schedule."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import yaml
from scipy.interpolate import PchipInterpolator

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class PolarTable:
    """One finite airfoil polar at a declared Reynolds number."""

    reynolds: float
    alpha_deg: tuple[float, ...]
    cl: tuple[float, ...]
    cd: tuple[float, ...]


@dataclass(frozen=True)
class AirfoilPolarFamily:
    """All Reynolds-number polars for one named airfoil."""

    name: str
    tables: tuple[PolarTable, ...]


@dataclass(frozen=True)
class V80AerodynamicData:
    """Validated aerodynamic geometry, polars, and operating data from WindIO YAML."""

    source_path: Path
    hub_radius_m: float
    tip_radius_m: float
    blade_count: int
    precone_deg: float
    rated_power_w: float
    air_density_kg_per_m3: float
    dynamic_viscosity_kg_per_m_s: float
    radial_positions_m: tuple[float, ...]
    chord_m: tuple[float, ...]
    twist_deg: tuple[float, ...]
    airfoil_names: tuple[str, ...]
    airfoils: tuple[AirfoilPolarFamily, ...]
    schedule_speed_mps: tuple[float, ...]
    schedule_rpm: tuple[float, ...]
    schedule_pitch_deg: tuple[float, ...]

    @property
    def airfoil_by_name(self) -> dict[str, AirfoilPolarFamily]:
        return {family.name: family for family in self.airfoils}

    @classmethod
    def from_yaml(cls, path: Path) -> "V80AerodynamicData":
        """Read the V80 file, failing explicitly for missing or invalid polars."""

        source = Path(path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"V80 reference turbine YAML not found: {source}")
        document = yaml.safe_load(source.read_text(encoding="utf-8"))
        try:
            assembly = document["assembly"]
            blade = document["components"]["blade"]
            outer = blade["outer_shape"]
            reference_axis_z = blade["reference_axis"]["z"]
            placements = outer["airfoils"]
            operating = document["operating"]
            precone_deg = float(document["components"]["hub"]["cone_angle"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Malformed V80 YAML structure in {source}.") from error

        tip_radius_m = 0.5 * float(assembly["rotor_diameter"])
        reference_axis_grid = np.asarray(reference_axis_z["grid"], dtype=float)
        reference_axis_values = np.asarray(reference_axis_z["values"], dtype=float)
        if (
            reference_axis_grid.shape != reference_axis_values.shape
            or reference_axis_grid.size < 2
            or not np.all(np.isfinite(np.r_[reference_axis_grid, reference_axis_values]))
            or np.any(np.diff(reference_axis_grid) <= 0.0)
        ):
            raise ValueError("V80 blade reference-axis z data are invalid.")
        blade_length_m = float(reference_axis_values[-1] - reference_axis_values[0])
        hub_radius_m = tip_radius_m - blade_length_m
        blade_count = int(assembly["number_of_blades"])
        rated_power_w = float(assembly["rated_power"])
        chord_grid = np.asarray(outer["chord"]["grid"], dtype=float)
        chord_values = np.asarray(outer["chord"]["values"], dtype=float)
        twist_grid = np.asarray(outer["twist"]["grid"], dtype=float)
        twist_values = np.asarray(outer["twist"]["values"], dtype=float)
        if chord_grid.size != 23 or chord_grid.shape != chord_values.shape:
            raise ValueError(
                "V80 YAML must contain 23 chord stations including hub/tip boundaries."
            )
        if twist_grid.shape != twist_values.shape or not np.allclose(chord_grid, twist_grid):
            raise ValueError("V80 chord and twist grids must be aligned.")
        if not np.all(np.isfinite(np.r_[chord_grid, chord_values, twist_values])):
            raise ValueError("V80 blade geometry contains non-finite values.")
        if np.any(np.diff(chord_grid) <= 0.0) or chord_grid[0] != 0.0 or chord_grid[-1] != 1.0:
            raise ValueError("V80 blade span grid must increase strictly from 0 to 1.")

        internal_span = chord_grid[1:-1]
        radial_positions_m = hub_radius_m + internal_span * (tip_radius_m - hub_radius_m)
        if radial_positions_m.size != 21 or np.any(np.diff(radial_positions_m) <= 0.0):
            raise ValueError(
                "V80 aerodynamic geometry must contain 21 increasing internal stations."
            )

        placement_pairs = sorted(
            (float(item["spanwise_position"]), str(item["name"])) for item in placements
        )
        station_airfoils: list[str] = []
        for span in internal_span:
            candidates = [name for position, name in placement_pairs if position <= span + 1.0e-12]
            if not candidates:
                raise ValueError(f"No airfoil is assigned at span fraction {span:.5f}.")
            station_airfoils.append(candidates[-1])

        parsed_airfoils: list[AirfoilPolarFamily] = []
        invalid_airfoils: list[str] = []
        for airfoil in document.get("airfoils", []):
            name = str(airfoil.get("name", "<unnamed>"))
            tables: list[PolarTable] = []
            try:
                re_sets = airfoil["polars"][0]["re_sets"]
                for re_set in re_sets:
                    grids = [
                        np.asarray(re_set[key]["grid"], dtype=float)
                        for key in ("cl", "cd")
                    ]
                    values = [
                        np.asarray(re_set[key]["values"], dtype=float)
                        for key in ("cl", "cd")
                    ]
                    if not all(np.array_equal(grids[0], grid) for grid in grids[1:]):
                        raise ValueError("Cl/Cd angle grids differ")
                    if not all(value.shape == grids[0].shape for value in values):
                        raise ValueError("Polar value lengths differ")
                    reynolds = float(re_set["re"])
                    combined = np.concatenate([grids[0], *values, np.asarray([reynolds])])
                    if grids[0].size < 2 or np.any(np.diff(grids[0]) <= 0.0):
                        raise ValueError("Polar angle grid is not strictly increasing")
                    if not np.all(np.isfinite(combined)) or reynolds <= 0.0:
                        raise ValueError("Polar contains non-finite or non-positive data")
                    tables.append(
                        PolarTable(
                            reynolds=reynolds,
                            alpha_deg=tuple(grids[0].tolist()),
                            cl=tuple(values[0].tolist()),
                            cd=tuple(values[1].tolist()),
                        )
                    )
            except (KeyError, TypeError, ValueError, IndexError):
                tables = []
            if tables:
                tables.sort(key=lambda item: item.reynolds)
                parsed_airfoils.append(AirfoilPolarFamily(name=name, tables=tuple(tables)))
            else:
                invalid_airfoils.append(name)

        available = {family.name for family in parsed_airfoils}
        referenced = set(station_airfoils)
        missing = sorted((referenced - available) | set(invalid_airfoils))
        if missing:
            raise ValueError(
                "V80 BEM requires finite Cl/Cd polars for: " + ", ".join(missing)
            )

        speed = np.asarray(operating["wind_speed_m_s"], dtype=float)
        rpm = np.asarray(operating["rotor_speed_rpm"], dtype=float)
        pitch = np.asarray(operating["blade_pitch_deg"], dtype=float)
        if not (speed.shape == rpm.shape == pitch.shape) or speed.size < 2:
            raise ValueError(
                "V80 operating speed, RPM, and pitch "
                "arrays must align."
            )
        if not np.all(np.isfinite(np.r_[speed, rpm, pitch])):
            raise ValueError("V80 operating schedule contains non-finite values.")
        speed_difference = np.diff(speed)
        if np.any(speed_difference < 0.0):
            raise ValueError("V80 operating wind speeds must be non-decreasing.")
        keep = np.r_[speed_difference != 0.0, True]
        duplicate_indices = np.flatnonzero(~keep)
        for index in duplicate_indices:
            if not (
                speed[index] == speed[index + 1]
                and rpm[index] == rpm[index + 1]
                and pitch[index] == pitch[index + 1]
            ):
                raise ValueError(
                    "Duplicate operating wind speeds must carry identical RPM and pitch."
                )
        speed, rpm, pitch = speed[keep], rpm[keep], pitch[keep]
        if np.any(np.diff(speed) <= 0.0):
            raise ValueError(
                "V80 operating wind speeds must be strictly increasing after deduplication."
            )

        scalar_values = np.asarray(
            [hub_radius_m, tip_radius_m, blade_count, precone_deg, rated_power_w], dtype=float
        )
        if (
            not np.all(np.isfinite(scalar_values))
            or hub_radius_m <= 0.0
            or tip_radius_m <= hub_radius_m
        ):
            raise ValueError("V80 rotor scalar data are invalid.")
        return cls(
            source_path=source,
            hub_radius_m=hub_radius_m,
            tip_radius_m=tip_radius_m,
            blade_count=blade_count,
            precone_deg=precone_deg,
            rated_power_w=rated_power_w,
            air_density_kg_per_m3=1.225,
            dynamic_viscosity_kg_per_m_s=1.81206e-5,
            radial_positions_m=tuple(radial_positions_m.tolist()),
            chord_m=tuple(chord_values[1:-1].tolist()),
            twist_deg=tuple(twist_values[1:-1].tolist()),
            airfoil_names=tuple(station_airfoils),
            airfoils=tuple(parsed_airfoils),
            schedule_speed_mps=tuple(speed.tolist()),
            schedule_rpm=tuple(rpm.tolist()),
            schedule_pitch_deg=tuple(pitch.tolist()),
        )


class OperatingSchedule:
    """Monotone cubic Hermite interpolation evaluated in PyTorch."""

    def __init__(self, data: V80AerodynamicData) -> None:
        self.speed_mps = data.schedule_speed_mps
        self._rpm_coefficients = self._coefficients(data.schedule_speed_mps, data.schedule_rpm)
        self._pitch_coefficients = self._coefficients(
            data.schedule_speed_mps, data.schedule_pitch_deg
        )

    @staticmethod
    def _coefficients(x: tuple[float, ...], y: tuple[float, ...]) -> tuple[tuple[float, ...], ...]:
        coefficients = PchipInterpolator(np.asarray(x), np.asarray(y), extrapolate=False).c
        return tuple(tuple(row.tolist()) for row in coefficients)

    def _evaluate(self, query: Tensor, coefficients: tuple[tuple[float, ...], ...]) -> Tensor:
        import torch

        knots = torch.as_tensor(self.speed_mps, dtype=query.dtype, device=query.device)
        bounded = query.clamp(min=float(self.speed_mps[0]), max=float(self.speed_mps[-1]))
        interval = torch.searchsorted(knots, bounded, right=True) - 1
        interval = interval.clamp(0, len(self.speed_mps) - 2)
        dx = bounded - knots[interval]
        c = torch.as_tensor(coefficients, dtype=query.dtype, device=query.device)
        return ((c[0, interval] * dx + c[1, interval]) * dx + c[2, interval]) * dx + c[3, interval]

    def evaluate(self, rotor_effective_speed_mps: Tensor) -> tuple[Tensor, Tensor]:
        """Return RPM and pitch radians using rotor-effective speed."""

        import torch

        rpm = self._evaluate(rotor_effective_speed_mps, self._rpm_coefficients)
        pitch_deg = self._evaluate(rotor_effective_speed_mps, self._pitch_coefficients)
        return rpm, torch.deg2rad(pitch_deg)
