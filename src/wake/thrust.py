"""Differentiable interpolation of operating-point thrust coefficients."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.interpolate import PchipInterpolator
from torch import Tensor


@lru_cache(maxsize=16)
def _load_curve(source: Path, mtime_ns: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Cache parsed curves while invalidating the cache when a file changes."""
    del mtime_ns, size
    document = yaml.safe_load(source.read_text(encoding="utf-8"))
    operating = document["operating"]
    speeds = np.asarray(operating["wind_speed_m_s"], dtype=float)
    coefficients = np.asarray(operating["thrust_coefficient"], dtype=float)
    if speeds.ndim != 1 or speeds.size < 2 or speeds.shape != coefficients.shape:
        raise ValueError(f"Invalid thrust curve in {source}: arrays must align.")
    if not np.isfinite(speeds).all() or not np.isfinite(coefficients).all():
        raise ValueError(f"Non-finite thrust curve in {source}.")
    delta = np.diff(speeds)
    if np.any(delta < 0) or np.any((coefficients < 0) | (coefficients >= 1)):
        raise ValueError(f"Invalid wind speed ordering or thrust coefficients in {source}.")
    duplicates = np.flatnonzero(delta == 0)
    if any(coefficients[i] != coefficients[i + 1] for i in duplicates):
        raise ValueError(f"Duplicate wind speeds have inconsistent thrust coefficients in {source}.")
    keep = np.r_[delta != 0, True]
    unique_speed = speeds[keep]
    return unique_speed, PchipInterpolator(unique_speed, coefficients[keep]).c


class ThrustCurve:
    """Zero-yaw turbine CT versus local inflow, with endpoint clamping.

    The table only describes operating states; endpoint clamping outside its
    range does not represent cut-in, cut-out, idling, or parked operation.
    """

    def __init__(self, path: str | Path) -> None:
        source = Path(path).expanduser().resolve()
        stat = source.stat()
        self.speed, self.polynomial = _load_curve(source, stat.st_mtime_ns, stat.st_size)

    def __call__(self, local_speed_mps: Tensor) -> Tensor:
        """Return CT with the same shape, dtype, device and gradients as speed."""
        knots = torch.as_tensor(self.speed, dtype=local_speed_mps.dtype, device=local_speed_mps.device)
        coefficients = torch.as_tensor(self.polynomial, dtype=local_speed_mps.dtype, device=local_speed_mps.device)
        speed = local_speed_mps.clamp(min=knots[0], max=knots[-1])
        index = torch.searchsorted(knots, speed.contiguous(), right=True).clamp(1, len(self.speed) - 1) - 1
        dx = speed - knots[index]
        return ((coefficients[0, index] * dx + coefficients[1, index]) * dx + coefficients[2, index]) * dx + coefficients[3, index]
