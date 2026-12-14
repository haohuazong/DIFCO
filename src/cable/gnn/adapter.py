"""Stable loading interface for the cable surrogate and future co-design use."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from .config import ModelConfig
from .model import GENConvCableModel


class RotorNormalizedCableSurrogate(nn.Module):
    """Apply a rotor-normalized GNN to layout coordinates supplied in metres."""

    def __init__(self, model: nn.Module, rotor_diameter_m: float) -> None:
        super().__init__()
        if rotor_diameter_m <= 0.0:
            raise ValueError("rotor_diameter_m must be positive.")
        self.model = model
        self.rotor_diameter_m = float(rotor_diameter_m)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def normalized_layout(self, layout_xy_m: Tensor, node_mask: Tensor | None = None) -> Tensor:
        """Return centered turbine coordinates in rotor-diameter units."""

        if layout_xy_m.ndim == 2:
            if node_mask is None:
                centroid = layout_xy_m.mean(dim=0, keepdim=True)
            else:
                active = node_mask.to(layout_xy_m.dtype).unsqueeze(-1)
                centroid = (layout_xy_m * active).sum(dim=0, keepdim=True) / active.sum().clamp_min(1.0)
        elif layout_xy_m.ndim == 3:
            if node_mask is None:
                centroid = layout_xy_m.mean(dim=1, keepdim=True)
            else:
                active = node_mask.to(layout_xy_m.dtype).unsqueeze(-1)
                centroid = (layout_xy_m * active).sum(dim=1, keepdim=True) / active.sum(
                    dim=1, keepdim=True
                ).clamp_min(1.0)
        else:
            raise ValueError("layout_xy_m must have shape [n, 2] or [batch, n, 2].")
        return (layout_xy_m - centroid) / self.rotor_diameter_m

    def forward(self, layout_xy_m: Tensor, node_mask: Tensor | None = None) -> Tensor:
        """Return predicted cable length in rotor-diameter units."""

        return self.model(self.normalized_layout(layout_xy_m, node_mask), node_mask)

    def length_m(self, layout_xy_m: Tensor, node_mask: Tensor | None = None) -> Tensor:
        """Return predicted physical cable length in metres."""

        return self(layout_xy_m, node_mask) * self.rotor_diameter_m


def load_cable_surrogate(
    checkpoint_path: Path,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
) -> nn.Module:
    """Load a trained cable model for differentiable inference.

    Checkpoints are always deserialized on CPU first. The returned model is in
    evaluation mode and converted to the requested device and dtype.
    """

    resolved = Path(checkpoint_path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Cable checkpoint not found: {resolved}")
    checkpoint = torch.load(resolved, map_location="cpu", weights_only=True)
    if "model_state_dict" not in checkpoint or "model_config" not in checkpoint:
        raise ValueError("Checkpoint is missing model_state_dict or model_config.")
    model_config = ModelConfig(**checkpoint["model_config"])
    if checkpoint.get("model_kind") != "genconv":
        raise ValueError("Expected the selected GENConv cable checkpoint")
    model = GENConvCableModel(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device=device, dtype=dtype).eval()


def load_rotor_normalized_surrogate(
    checkpoint_path: Path,
    rotor_diameter_m: float,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
) -> RotorNormalizedCableSurrogate:
    """Load and freeze the metre-coordinate adapter used by farm optimization."""

    model = load_cable_surrogate(checkpoint_path, device=device, dtype=dtype)
    return RotorNormalizedCableSurrogate(model, rotor_diameter_m).to(
        device=device, dtype=dtype
    ).eval()
