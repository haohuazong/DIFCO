"""Differentiable geometric constraints for wind-farm co-design."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class ConvexPolygonSite:
    """A counter-clockwise convex site polygon in map coordinates."""

    vertices_m: Tensor

    def __post_init__(self) -> None:
        if self.vertices_m.ndim != 2 or self.vertices_m.shape[1] != 2:
            raise ValueError("vertices_m must have shape [n_vertices, 2].")
        if self.vertices_m.shape[0] < 3:
            raise ValueError("A site polygon requires at least three vertices.")
        edges = torch.roll(self.vertices_m, shifts=-1, dims=0) - self.vertices_m
        area_twice = (
            self.vertices_m[:, 0] * torch.roll(self.vertices_m[:, 1], -1)
            - self.vertices_m[:, 1] * torch.roll(self.vertices_m[:, 0], -1)
        ).sum()
        if not bool((area_twice > 0.0).detach()):
            raise ValueError("vertices_m must be counter-clockwise.")
        if bool((torch.linalg.vector_norm(edges, dim=1) <= 0.0).any().detach()):
            raise ValueError("Site polygon cannot contain repeated adjacent vertices.")
        next_edges = torch.roll(edges, shifts=-1, dims=0)
        corner_cross = edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]
        if bool((corner_cross < 0.0).any().detach()):
            raise ValueError("vertices_m must define a convex polygon.")

    def signed_margin_m(self, positions_m: Tensor) -> Tensor:
        """Return one positive-inside signed margin per position."""

        vertices = self.vertices_m.to(dtype=positions_m.dtype, device=positions_m.device)
        next_vertices = torch.roll(vertices, shifts=-1, dims=0)
        edges = next_vertices - vertices
        relative = positions_m[:, None, :] - vertices[None, :, :]
        cross_product = (
            edges[None, :, 0] * relative[:, :, 1]
            - edges[None, :, 1] * relative[:, :, 0]
        )
        edge_lengths = torch.linalg.vector_norm(edges, dim=1)
        return (cross_product / edge_lengths[None, :]).min(dim=1).values
