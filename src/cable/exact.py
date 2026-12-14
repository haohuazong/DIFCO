"""Exact Euclidean minimum-spanning-tree cable labels and local gradients."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.sparse import csr_array
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist
from torch import Tensor


@dataclass(frozen=True)
class MSTResult:
    """Exact turbine-only cable result for one layout.

    ``coordinate_gradient`` is the exact derivative while the selected tree
    topology stays unchanged. At equal-edge topology switches the MST length
    remains continuous but is generally not differentiable.
    """

    length_m: float
    edges: NDArray[np.int64]
    coordinate_gradient: NDArray[np.float64]


def _validated_layout(layout_xy_m: NDArray[np.float64]) -> NDArray[np.float64]:
    points = np.asarray(layout_xy_m, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] < 1:
        raise ValueError("layout_xy_m must have shape [n_turbines >= 1, 2].")
    if not np.isfinite(points).all():
        raise ValueError("layout_xy_m must contain only finite coordinates.")
    if points.shape[0] > 1:
        distances = cdist(points, points)
        np.fill_diagonal(distances, np.inf)
        if float(distances.min()) <= 0.0:
            raise ValueError("Turbine coordinates must be distinct.")
    return points


def compute_mst(layout_xy_m: NDArray[np.float64]) -> MSTResult:
    """Compute the exact straight-line Euclidean MST using SciPy Kruskal."""

    points = _validated_layout(layout_xy_m)
    turbine_count = points.shape[0]
    if turbine_count == 1:
        return MSTResult(
            length_m=0.0,
            edges=np.empty((0, 2), dtype=np.int64),
            coordinate_gradient=np.zeros_like(points),
        )

    distances = cdist(points, points)
    np.fill_diagonal(distances, 0.0)
    tree = minimum_spanning_tree(csr_array(distances)).tocoo()
    raw_edges = np.column_stack([tree.row, tree.col]).astype(np.int64, copy=False)
    edges = np.sort(raw_edges, axis=1)
    edges = edges[np.lexsort((edges[:, 1], edges[:, 0]))]
    if edges.shape != (turbine_count - 1, 2):
        raise RuntimeError("The complete Euclidean graph did not yield a spanning tree.")

    delta = points[edges[:, 0]] - points[edges[:, 1]]
    edge_lengths = np.linalg.norm(delta, axis=1)
    gradient = np.zeros_like(points)
    unit = delta / edge_lengths[:, None]
    np.add.at(gradient, edges[:, 0], unit)
    np.add.at(gradient, edges[:, 1], -unit)
    return MSTResult(
        length_m=float(edge_lengths.sum()),
        edges=edges,
        coordinate_gradient=gradient,
    )


def mst_length_autograd(layout_xy_m: Tensor) -> Tensor:
    """Return exact MST length with gradients through the selected edge lengths.

    Edge selection is performed on detached CPU coordinates. Autograd therefore
    returns the exact local derivative almost everywhere, but does not
    differentiate through a change of MST topology.
    """

    if layout_xy_m.ndim != 2 or layout_xy_m.shape[1] != 2 or layout_xy_m.shape[0] < 1:
        raise ValueError("layout_xy_m must have shape [n_turbines >= 1, 2].")
    result = compute_mst(layout_xy_m.detach().cpu().double().numpy())
    if result.edges.shape[0] == 0:
        return layout_xy_m.sum() * 0.0
    edges = torch.as_tensor(result.edges, dtype=torch.long, device=layout_xy_m.device)
    delta = layout_xy_m[edges[:, 0]] - layout_xy_m[edges[:, 1]]
    return torch.linalg.vector_norm(delta, dim=1).sum()
