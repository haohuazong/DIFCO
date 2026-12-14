"""Cable objectives and exact MST audit helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch import nn

from difco.core.paths import CABLE_NEURAL_NETWORK_ROOT
from .config import CableConstraintParameters, LEARNED_CABLE_BACKENDS
from .exact import MSTResult, compute_mst
from .gnn import (
    RotorNormalizedCableSurrogate,
    load_rotor_normalized_surrogate,
)
from .smooth import RotorNormalizedSmoothMST


@dataclass(frozen=True)
class CableAudit:
    """Detached exact-MST diagnostics in D and metre units."""

    length_d: float
    length_m: float
    edges: np.ndarray


@dataclass(frozen=True)
class CableEstimate:
    """Differentiable cable objective and physical-length estimate in D units."""

    objective_d: Tensor
    predicted_length_d: Tensor
    raw_free_energy_d: Tensor | None = None
    expected_length_d: Tensor | None = None
    temperature_d: float | None = None


class CableObjective(nn.Module):
    """Common callable interface for learned and analytical cable backends."""

    backend: str

    def forward(self, positions_m: Tensor) -> CableEstimate:
        raise NotImplementedError


class GNNCableObjective(CableObjective):
    """Expose the validated GNN prediction through the common cable interface."""

    def __init__(
        self,
        surrogate: RotorNormalizedCableSurrogate,
        *,
        backend: str,
    ) -> None:
        super().__init__()
        self.surrogate = surrogate
        self.backend = backend

    def forward(self, positions_m: Tensor) -> CableEstimate:
        predicted = self.surrogate(positions_m)
        return CableEstimate(
            objective_d=predicted,
            predicted_length_d=predicted,
        )


class SmoothMSTCableObjective(CableObjective):
    """Expose normalized free energy and expected length for smooth MSTs."""

    backend = "smooth_mst"

    def __init__(self, model: RotorNormalizedSmoothMST) -> None:
        super().__init__()
        self.model = model

    def forward(self, positions_m: Tensor) -> CableEstimate:
        result = self.model.evaluate(positions_m)
        return CableEstimate(
            objective_d=result.normalized_free_energy_d,
            predicted_length_d=result.expected_length_d,
            raw_free_energy_d=result.raw_free_energy_d,
            expected_length_d=result.expected_length_d,
            temperature_d=result.temperature_d,
        )


def build_cable_objective(
    settings: CableConstraintParameters,
    rotor_diameter_m: float,
    device: torch.device,
) -> tuple[CableObjective, dict[str, object]]:
    """Build the configured differentiable cable backend and its metadata."""

    if settings.backend in LEARNED_CABLE_BACKENDS:
        surrogate = load_rotor_normalized_surrogate(
            CABLE_NEURAL_NETWORK_ROOT / "model.pt",
            rotor_diameter_m,
            device=device,
        )
        return GNNCableObjective(surrogate, backend=settings.backend), {
            "backend": settings.backend,
            "selected_model": {
                "registry": "models/cable_length",
                "architecture": "genconv",
            },
        }
    if settings.backend == "smooth_mst":
        model = RotorNormalizedSmoothMST(
            rotor_diameter_m,
            temperature_d=settings.smooth_mst_temperature_d,
        )
        return SmoothMSTCableObjective(model), {
            "backend": "smooth_mst",
            "temperature_d": settings.smooth_mst_temperature_d,
        }
    raise ValueError(f"Unknown cable backend: {settings.backend}")


def exact_cable_audit(positions_m: Tensor, rotor_diameter_m: float) -> CableAudit:
    """Evaluate the exact detached MST after converting coordinates to D units."""

    if rotor_diameter_m <= 0.0:
        raise ValueError("rotor_diameter_m must be positive.")
    positions_d = positions_m.detach().cpu().double().numpy() / rotor_diameter_m
    positions_d -= positions_d.mean(axis=0, keepdims=True)
    result: MSTResult = compute_mst(positions_d)
    return CableAudit(
        length_d=result.length_m,
        length_m=result.length_m * rotor_diameter_m,
        edges=result.edges,
    )


def relative_surrogate_error(predicted_length_d: Tensor, audit: CableAudit) -> float:
    """Return the detached relative length error against the exact MST."""

    return abs(float(predicted_length_d.detach().cpu()) - audit.length_d) / max(
        audit.length_d, 1.0e-12
    )
