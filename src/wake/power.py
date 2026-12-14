"""Differentiable electrical power from the selected turbine operating table."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
import yaml
from scipy.interpolate import PchipInterpolator
from torch import Tensor

def power_equivalent_speed(rotor_speed_mps: Tensor, disk_weights: Tensor) -> Tensor:
    """Cube-mean inflow over the final two rotor-quadrature dimensions."""
    return ((rotor_speed_mps.pow(3) * disk_weights).sum(dim=(-2, -1)) / disk_weights.sum(dim=(-2, -1))).clamp_min(0).pow(1 / 3)

@lru_cache(maxsize=16)
def _table(path: Path, mtime: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    del mtime, size
    operating = yaml.safe_load(path.read_text(encoding="utf-8"))["operating"]
    speed = np.asarray(operating["wind_speed_m_s"], dtype=float)
    power = np.asarray(operating["electrical_power_mw"], dtype=float)
    if speed.ndim != 1 or len(speed) < 2 or speed.shape != power.shape or not np.isfinite(speed).all() or not np.isfinite(power).all() or np.any(power < 0) or np.any(np.diff(speed) <= 0):
        raise ValueError(f"Invalid turbine power curve: {path}")
    return speed, PchipInterpolator(speed, power).c

class PowerCurve:
    """PCHIP electrical power in MW; zero outside the tabulated operating range."""
    def __init__(self, path: str | Path) -> None:
        path = Path(path).expanduser().resolve()
        stat = path.stat()
        self.speed, self.coefficients = _table(path, stat.st_mtime_ns, stat.st_size)

    def __call__(self, speed_mps: Tensor) -> Tensor:
        knots = torch.as_tensor(self.speed, dtype=speed_mps.dtype, device=speed_mps.device)
        c = torch.as_tensor(self.coefficients, dtype=speed_mps.dtype, device=speed_mps.device)
        speed = speed_mps.clamp(knots[0], knots[-1])
        index = torch.searchsorted(knots, speed.contiguous(), right=True).clamp(1, len(knots)-1)-1
        dx = speed-knots[index]
        value = ((c[0,index]*dx+c[1,index])*dx+c[2,index])*dx+c[3,index]
        return torch.where((speed_mps >= knots[0]) & (speed_mps <= knots[-1]), value, torch.zeros_like(value))

def curve_power(curve: PowerCurve, speed: Tensor, ambient: Tensor, yaw_factor: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    power = curve(speed) * yaw_factor
    reference = curve(ambient)
    while reference.ndim < power.ndim:
        reference = reference.unsqueeze(-1)
    valid = (reference > 0).expand_as(power)
    denominator = torch.where(reference > 0, reference, torch.ones_like(reference))
    ratio = torch.where(valid, power / denominator, torch.zeros_like(power))
    return power, ratio, valid
