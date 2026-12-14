"""Entropy-regularized differentiable spanning-tree cable objectives."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class SmoothMSTResult:
    """Differentiable statistics of a Gibbs distribution over spanning trees.

    All scalar lengths use the same units as the supplied edge costs.  For the
    wind-farm adapter these are rotor-diameter units.  ``edge_index`` has shape
    ``[num_edges, 2]`` and ``edge_marginals[e]`` is the probability that edge
    ``e`` belongs to a tree drawn from the Gibbs distribution.
    """

    raw_free_energy_d: Tensor
    normalized_free_energy_d: Tensor
    expected_length_d: Tensor
    edge_marginals: Tensor
    edge_index: Tensor
    edge_cost_d: Tensor
    log_partition: Tensor
    temperature_d: float


def _validated_edge_index(edge_index: Tensor, node_count: int) -> Tensor:
    if node_count < 1:
        raise ValueError("node_count must be positive.")
    if edge_index.ndim != 2 or edge_index.shape[1] != 2:
        raise ValueError("edge_index must have shape [num_edges, 2].")
    if edge_index.dtype != torch.long:
        raise TypeError("edge_index must use torch.long indices.")
    if edge_index.numel() == 0:
        if node_count == 1:
            return edge_index
        raise ValueError("A graph with multiple nodes must contain edges.")
    if bool(torch.any(edge_index < 0).detach().cpu()) or bool(
        torch.any(edge_index >= node_count).detach().cpu()
    ):
        raise ValueError("edge_index contains a node outside [0, node_count).")
    if bool(torch.any(edge_index[:, 0] == edge_index[:, 1]).detach().cpu()):
        raise ValueError("Self-loops are not valid spanning-tree edges.")
    canonical = torch.sort(edge_index, dim=1).values
    if torch.unique(canonical, dim=0).shape[0] != canonical.shape[0]:
        raise ValueError("edge_index must not contain duplicate undirected edges.")
    return edge_index


def _incidence_matrix(
    edge_index: Tensor,
    node_count: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    """Return an arbitrarily oriented node-edge incidence matrix."""

    edge_count = edge_index.shape[0]
    incidence = torch.zeros((node_count, edge_count), dtype=dtype, device=device)
    columns = torch.arange(edge_count, device=device)
    incidence[edge_index[:, 0], columns] = 1.0
    incidence[edge_index[:, 1], columns] = -1.0
    return incidence


def _log_spanning_tree_count(incidence: Tensor) -> Tensor:
    """Return the logarithm of the unweighted spanning-tree count."""

    node_count = incidence.shape[0]
    if node_count == 1:
        return incidence.sum() * 0.0
    laplacian = incidence @ incidence.T
    reduced = laplacian[:-1, :-1]
    sign, log_absolute_determinant = torch.linalg.slogdet(reduced)
    if float(sign.detach().cpu()) <= 0.0:
        raise ValueError("edge_index must define a connected graph.")
    return log_absolute_determinant.detach()


def smooth_spanning_tree_from_edge_costs(
    edge_cost_d: Tensor,
    edge_index: Tensor,
    node_count: int,
    *,
    temperature_d: float = 0.5,
    log_tree_count: Tensor | float | None = None,
) -> SmoothMSTResult:
    """Evaluate a smooth spanning-tree distribution for a fixed graph.

    The Gibbs weight of a tree is proportional to
    ``exp(-sum(edge_cost_d[tree]) / temperature_d)``.  The raw free energy is
    ``-temperature_d * log(Z)``.  The normalized free energy adds
    ``temperature_d * log(number_of_trees)``; this constant leaves gradients
    unchanged and makes the value zero when every edge cost is zero.
    """

    if edge_cost_d.ndim != 1:
        raise ValueError("edge_cost_d must have shape [num_edges].")
    if edge_cost_d.dtype != torch.float64:
        raise TypeError("edge_cost_d must use torch.float64.")
    if not bool(torch.isfinite(edge_cost_d).all().detach().cpu()):
        raise ValueError("edge_cost_d must contain only finite values.")
    if bool(torch.any(edge_cost_d < 0.0).detach().cpu()):
        raise ValueError("edge_cost_d must be non-negative.")
    if not math.isfinite(temperature_d) or temperature_d <= 0.0:
        raise ValueError("temperature_d must be finite and positive.")

    edge_index = _validated_edge_index(edge_index, node_count).to(
        device=edge_cost_d.device
    )
    if edge_index.shape[0] != edge_cost_d.shape[0]:
        raise ValueError("edge_cost_d and edge_index must contain the same edges.")

    if node_count == 1:
        zero = edge_cost_d.sum() * 0.0
        return SmoothMSTResult(
            raw_free_energy_d=zero,
            normalized_free_energy_d=zero,
            expected_length_d=zero,
            edge_marginals=edge_cost_d.clone(),
            edge_index=edge_index,
            edge_cost_d=edge_cost_d,
            log_partition=zero,
            temperature_d=float(temperature_d),
        )

    incidence = _incidence_matrix(
        edge_index,
        node_count,
        dtype=edge_cost_d.dtype,
        device=edge_cost_d.device,
    )
    if log_tree_count is None:
        log_tree_count_tensor = _log_spanning_tree_count(incidence)
    else:
        log_tree_count_tensor = torch.as_tensor(
            log_tree_count,
            dtype=edge_cost_d.dtype,
            device=edge_cost_d.device,
        ).detach()
        if log_tree_count_tensor.ndim != 0 or not bool(
            torch.isfinite(log_tree_count_tensor).detach().cpu()
        ):
            raise ValueError("log_tree_count must be a finite scalar.")

    temperature = edge_cost_d.new_tensor(float(temperature_d))
    cost_shift = edge_cost_d.min().detach()
    edge_weight = torch.exp(-(edge_cost_d - cost_shift) / temperature)
    laplacian = (incidence * edge_weight.unsqueeze(0)) @ incidence.T
    reduced_laplacian = laplacian[:-1, :-1]
    cholesky, info = torch.linalg.cholesky_ex(reduced_laplacian)
    if int(info.detach().cpu()) != 0 or not bool(
        torch.isfinite(cholesky).all().detach().cpu()
    ):
        raise RuntimeError(
            "The reduced weighted Laplacian is not numerically positive definite. "
            "The graph may be disconnected or temperature_d may be too small."
        )

    log_partition_shifted = 2.0 * torch.log(torch.diagonal(cholesky)).sum()
    log_partition = (
        log_partition_shifted
        - (node_count - 1) * cost_shift / temperature
    )
    raw_free_energy = -temperature * log_partition
    normalized_free_energy = (
        raw_free_energy + temperature * log_tree_count_tensor
    )

    reduced_incidence = incidence[:-1]
    solved_incidence = torch.cholesky_solve(reduced_incidence, cholesky)
    effective_resistance = (reduced_incidence * solved_incidence).sum(dim=0)
    edge_marginals = edge_weight * effective_resistance
    expected_length = (edge_marginals * edge_cost_d).sum()

    return SmoothMSTResult(
        raw_free_energy_d=raw_free_energy,
        normalized_free_energy_d=normalized_free_energy,
        expected_length_d=expected_length,
        edge_marginals=edge_marginals,
        edge_index=edge_index,
        edge_cost_d=edge_cost_d,
        log_partition=log_partition,
        temperature_d=float(temperature_d),
    )


def smooth_mst_relaxation(
    layout_xy_d: Tensor,
    *,
    temperature_d: float = 0.5,
) -> SmoothMSTResult:
    """Evaluate the smooth complete-graph MST relaxation for one layout.

    ``layout_xy_d`` must have shape ``[num_turbines, 2]`` and use
    rotor-diameter units.  The complete graph is fixed; only its Euclidean edge
    costs depend on the layout.
    """

    if layout_xy_d.ndim != 2 or layout_xy_d.shape[1] != 2:
        raise ValueError("layout_xy_d must have shape [num_turbines, 2].")
    if layout_xy_d.shape[0] < 1:
        raise ValueError("layout_xy_d must contain at least one turbine.")
    if layout_xy_d.dtype != torch.float64:
        raise TypeError("layout_xy_d must use torch.float64.")
    if not bool(torch.isfinite(layout_xy_d).all().detach().cpu()):
        raise ValueError("layout_xy_d must contain only finite coordinates.")

    node_count = layout_xy_d.shape[0]
    if node_count == 1:
        empty_edges = torch.empty(
            (0, 2), dtype=torch.long, device=layout_xy_d.device
        )
        empty_cost = layout_xy_d.new_empty((0,))
        return smooth_spanning_tree_from_edge_costs(
            empty_cost,
            empty_edges,
            1,
            temperature_d=temperature_d,
            log_tree_count=0.0,
        )

    edge_index = torch.triu_indices(
        node_count,
        node_count,
        offset=1,
        device=layout_xy_d.device,
    ).T.contiguous()
    delta = layout_xy_d[edge_index[:, 0]] - layout_xy_d[edge_index[:, 1]]
    edge_cost = torch.linalg.vector_norm(delta, dim=1)
    if bool(torch.any(edge_cost <= 0.0).detach().cpu()):
        raise ValueError("Turbine coordinates must be distinct.")
    log_tree_count = (node_count - 2) * math.log(node_count)
    return smooth_spanning_tree_from_edge_costs(
        edge_cost,
        edge_index,
        node_count,
        temperature_d=temperature_d,
        log_tree_count=log_tree_count,
    )


class RotorNormalizedSmoothMST(nn.Module):
    """Apply the smooth MST relaxation to metre-valued turbine positions."""

    def __init__(self, rotor_diameter_m: float, temperature_d: float = 0.5) -> None:
        super().__init__()
        if not math.isfinite(rotor_diameter_m) or rotor_diameter_m <= 0.0:
            raise ValueError("rotor_diameter_m must be finite and positive.")
        if not math.isfinite(temperature_d) or temperature_d <= 0.0:
            raise ValueError("temperature_d must be finite and positive.")
        self.rotor_diameter_m = float(rotor_diameter_m)
        self.temperature_d = float(temperature_d)

    def evaluate(self, positions_m: Tensor) -> SmoothMSTResult:
        """Return all smooth spanning-tree diagnostics in D units."""

        centered_m = positions_m - positions_m.mean(dim=0, keepdim=True)
        return smooth_mst_relaxation(
            centered_m / self.rotor_diameter_m,
            temperature_d=self.temperature_d,
        )

    def forward(self, positions_m: Tensor) -> Tensor:
        """Return normalized free energy in rotor-diameter units."""

        return self.evaluate(positions_m).normalized_free_energy_d

    def expected_length_d(self, positions_m: Tensor) -> Tensor:
        """Return the marginal-weighted expected tree length in D units."""

        return self.evaluate(positions_m).expected_length_d

    def expected_length_m(self, positions_m: Tensor) -> Tensor:
        """Return the marginal-weighted expected tree length in metres."""

        return self.expected_length_d(positions_m) * self.rotor_diameter_m
