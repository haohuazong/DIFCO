"""Rotor-normalized, connectivity-aware cable-length graph surrogate."""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import ModelConfig


def _validated_inputs(
    layout_xy_d: Tensor,
    node_mask: Tensor | None,
) -> tuple[Tensor, Tensor, bool]:
    unbatched = layout_xy_d.ndim == 2
    if unbatched:
        layout_xy_d = layout_xy_d.unsqueeze(0)
    if layout_xy_d.ndim != 3 or layout_xy_d.shape[-1] != 2:
        raise ValueError("layout_xy_d must have shape [n, 2] or [batch, n, 2].")
    batch, node_count, _ = layout_xy_d.shape
    if node_mask is None:
        node_mask = torch.ones(
            (batch, node_count), dtype=torch.bool, device=layout_xy_d.device
        )
    else:
        if unbatched and node_mask.ndim == 1:
            node_mask = node_mask.unsqueeze(0)
        if node_mask.shape != (batch, node_count):
            raise ValueError("node_mask must match the leading layout dimensions.")
        node_mask = node_mask.to(device=layout_xy_d.device, dtype=torch.bool)
    counts = node_mask.sum(dim=1)
    if torch.any(counts < 1):
        raise ValueError("Every graph must contain at least one turbine.")
    expected = torch.arange(node_count, device=layout_xy_d.device)[None, :] < counts[:, None]
    if not bool(torch.equal(node_mask, expected)):
        raise ValueError("Padded nodes must follow all real nodes in node_mask.")
    if not bool(torch.isfinite(layout_xy_d).all().detach()):
        raise ValueError("layout_xy_d must contain finite coordinates.")
    return layout_xy_d, node_mask, unbatched


class SmoothMLP(nn.Module):
    """Two-layer SiLU network used throughout the differentiable surrogate."""

    def __init__(self, input_features: int, hidden_features: int, output_features: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_features, hidden_features),
            nn.SiLU(),
            nn.Linear(hidden_features, output_features),
        )

    def forward(self, values: Tensor) -> Tensor:
        return self.layers(values)


class _StructuredCableModel(nn.Module):
    """Common invariant encoder and matrix-tree readout for benchmark backbones."""

    model_kind: ModelKind

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        hidden = self.config.hidden_features
        radial = self.config.radial_basis_features
        self.register_buffer(
            "radial_centres",
            torch.linspace(0.0, self.config.maximum_log_distance, radial),
        )
        spacing = self.config.maximum_log_distance / max(radial - 1, 1)
        self.register_buffer(
            "radial_inverse_width_squared",
            torch.tensor(1.0 / max(spacing, 1.0e-6) ** 2),
        )
        self.node_encoder = SmoothMLP(radial + 1, hidden, hidden)
        edge_features = max(hidden // 2, self.config.attention_heads)
        self.edge_projection = nn.Linear(hidden, edge_features, bias=False)
        self.distance_edge_score = SmoothMLP(radial, hidden, 1)
        self.length_correction = SmoothMLP(hidden + 1, hidden, 1)
        nn.init.zeros_(self.length_correction.layers[2].weight)
        nn.init.zeros_(self.length_correction.layers[2].bias)
        initial = math.log(math.expm1(self.config.initial_tree_temperature))
        self.raw_tree_temperature = nn.Parameter(torch.tensor(initial))

    def _radial_features(self, distance_d: Tensor) -> Tensor:
        log_distance = torch.log1p(distance_d).clamp_max(
            self.config.maximum_log_distance
        )
        difference = log_distance.unsqueeze(-1) - self.radial_centres
        return torch.exp(-self.radial_inverse_width_squared * difference.square())

    def _encoded_inputs(
        self,
        layout_xy_d: Tensor,
        node_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, bool]:
        layout, mask, unbatched = _validated_inputs(
            layout_xy_d, node_mask
        )
        batch, node_count, _ = layout.shape
        count = mask.sum(dim=1).to(layout.dtype)
        centroid = (layout * mask.unsqueeze(-1)).sum(dim=1) / count[:, None]
        centered = (layout - centroid[:, None, :]) * mask.unsqueeze(-1)
        delta = centered[:, :, None, :] - centered[:, None, :, :]
        distance = torch.linalg.vector_norm(delta, dim=-1)
        identity = torch.eye(node_count, dtype=torch.bool, device=layout.device)
        pair_mask_bool = mask[:, :, None] & mask[:, None, :] & ~identity.unsqueeze(0)
        pair_mask = pair_mask_bool.to(layout.dtype)
        radial = self._radial_features(distance) * pair_mask.unsqueeze(-1)
        degree = pair_mask.sum(dim=2, keepdim=True).clamp_min(1.0)
        signature = radial.sum(dim=2) / degree
        log_count = torch.log(count).view(batch, 1, 1).expand(-1, node_count, -1)
        features = self.node_encoder(torch.cat([signature, log_count], dim=-1))
        features = features * mask.unsqueeze(-1)
        return (
            features,
            radial,
            distance,
            pair_mask,
            pair_mask_bool,
            mask,
            unbatched,
        )

    def _process(
        self,
        features: Tensor,
        radial: Tensor,
        distance: Tensor,
        pair_mask: Tensor,
        node_mask: Tensor,
    ) -> Tensor:
        raise NotImplementedError

    def _tree_marginals(
        self,
        edge_logits: Tensor,
        distance_d: Tensor,
        pair_mask: Tensor,
        node_mask: Tensor,
    ) -> Tensor:
        """Return differentiable weighted-spanning-tree edge marginals."""

        _, node_count, _ = distance_d.shape
        if node_count == 1:
            return torch.zeros_like(distance_d)
        pair_count = pair_mask.sum(dim=(1, 2)).clamp_min(1.0)
        mean_distance = (distance_d * pair_mask).sum(dim=(1, 2)) / pair_count
        relative_distance = distance_d / mean_distance[:, None, None].clamp_min(1.0e-12)
        temperature = F.softplus(self.raw_tree_temperature)
        # Keep this specialised readout numerically aligned with the common
        # matrix-tree path above. Graph-transformer logits may be non-finite
        # during early auxiliary parent--child passes.
        stable_logits = torch.nan_to_num(
            edge_logits,
            nan=0.0,
            posinf=30.0,
            neginf=-30.0,
        ).clamp(min=-30.0, max=30.0)
        log_weight = stable_logits - temperature * relative_distance
        masked = torch.where(
            pair_mask.bool(), log_weight, torch.full_like(log_weight, -torch.inf)
        )
        maximum = masked.amax(dim=(1, 2), keepdim=True)
        stabilized = (log_weight - maximum).clamp(min=-30.0, max=0.0)
        weights = torch.exp(stabilized) * pair_mask
        weights = 0.5 * (weights + weights.transpose(1, 2))

        original_dtype = weights.dtype
        if weights.dtype == torch.float32:
            weights = weights.double()
            pair_mask = pair_mask.double()
            node_mask = node_mask.to(device=weights.device)

        laplacian = torch.diag_embed(weights.sum(dim=2)) - weights
        valid = node_mask.to(weights.dtype)
        count = valid.sum(dim=1).clamp_min(1.0)
        valid_outer = valid[:, :, None] * valid[:, None, :]
        projector = valid_outer / count[:, None, None]
        invalid_diagonal = torch.diag_embed((~node_mask).to(weights.dtype))
        diagonal = torch.diagonal(laplacian, dim1=1, dim2=2)
        scale = ((diagonal * valid).sum(dim=1) / count).clamp_min(1.0)
        regularization = (
            self.config.laplacian_regularization
            * scale[:, None, None]
            * torch.diag_embed(valid)
        )
        system = laplacian + projector + invalid_diagonal + regularization
        inverse = torch.linalg.inv(system)
        potential = (inverse - projector) * valid_outer
        diagonal = torch.diagonal(potential, dim1=1, dim2=2)
        resistance = (
            diagonal[:, :, None]
            + diagonal[:, None, :]
            - potential
            - potential.transpose(1, 2)
        ).clamp_min(0.0)
        return (weights * resistance * pair_mask).to(original_dtype)

    def forward_with_edge_logits(
        self,
        layout_xy_d: Tensor,
        node_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        (
            features,
            radial,
            distance,
            pair_mask,
            pair_mask_bool,
            mask,
            unbatched,
        ) = self._encoded_inputs(layout_xy_d, node_mask)
        features = self._process(features, radial, distance, pair_mask, mask)
        count = mask.sum(dim=1).to(features.dtype)
        edge_nodes = self.edge_projection(features)
        contextual = torch.einsum("bif,bjf->bij", edge_nodes, edge_nodes)
        contextual = contextual / edge_nodes.shape[-1] ** 0.5
        distance_score = self.distance_edge_score(radial).squeeze(-1)
        raw_logits = contextual + distance_score
        raw_logits = self.config.maximum_edge_logit * torch.tanh(raw_logits)
        edge_logits = 0.5 * (raw_logits + raw_logits.transpose(1, 2))
        marginals = self._tree_marginals(edge_logits, distance, pair_mask, mask)
        node_count = distance.shape[1]
        upper = torch.triu(
            torch.ones((node_count, node_count), dtype=torch.bool, device=distance.device),
            diagonal=1,
        )
        upper_mask = pair_mask_bool & upper.unsqueeze(0)
        length_d = (marginals * distance * upper_mask.to(distance.dtype)).sum(dim=(1, 2))
        pooled = (features * mask.unsqueeze(-1)).sum(dim=1) / count[:, None]
        correction_input = torch.cat([pooled, torch.log(count).unsqueeze(-1)], dim=1)
        correction_log = 0.5 * torch.tanh(
            self.length_correction(correction_input).squeeze(-1)
        )
        length_d = length_d * torch.exp(correction_log)
        if unbatched:
            return length_d[0], edge_logits[0], upper_mask[0]
        return length_d, edge_logits, upper_mask

    def forward(self, layout_xy_d: Tensor, node_mask: Tensor | None = None) -> Tensor:
        length_d, _, _ = self.forward_with_edge_logits(layout_xy_d, node_mask)
        return length_d


class GENConvBlock(nn.Module):
    """SoftMax GENConv-style aggregation with pre-activation and MsgNorm."""

    def __init__(self, hidden_features: int, radial_features: int) -> None:
        super().__init__()
        self.pre_norm = nn.LayerNorm(hidden_features)
        self.neighbour_projection = nn.Linear(hidden_features, hidden_features, bias=False)
        self.edge_projection = SmoothMLP(radial_features, hidden_features, hidden_features)
        self.update = SmoothMLP(2 * hidden_features, 2 * hidden_features, hidden_features)
        self.message_scale = nn.Parameter(torch.tensor(1.0))
        self.raw_softmax_beta = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        node_features: Tensor,
        radial: Tensor,
        pair_mask: Tensor,
        node_mask: Tensor,
    ) -> Tensor:
        active = node_mask.to(node_features.dtype).unsqueeze(-1)
        preactivated = F.silu(self.pre_norm(node_features)) * active
        neighbour = self.neighbour_projection(preactivated)[:, None, :, :]
        edge = self.edge_projection(radial)
        messages = F.relu(neighbour + edge) + 1.0e-7
        beta = F.softplus(self.raw_softmax_beta)
        logits = beta * messages
        logits = logits.masked_fill(~pair_mask.bool().unsqueeze(-1), -torch.inf)
        weights = torch.softmax(logits, dim=2)
        weights = torch.nan_to_num(weights) * pair_mask.unsqueeze(-1)
        aggregate = (weights * messages).sum(dim=2)
        feature_norm = torch.linalg.vector_norm(node_features, dim=-1, keepdim=True)
        message_norm = torch.linalg.vector_norm(aggregate, dim=-1, keepdim=True)
        aggregate = (
            self.message_scale
            * feature_norm
            * aggregate
            / message_norm.clamp_min(1.0e-12)
        )
        delta = self.update(torch.cat([preactivated, aggregate], dim=-1))
        return (node_features + delta) * active


class GENConvCableModel(_StructuredCableModel):
    """DeeperGCN/Duthe-inspired GENConv cable surrogate."""

    model_kind: ModelKind = "genconv"

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__(config)
        self.blocks = nn.ModuleList(
            [
                GENConvBlock(
                    self.config.hidden_features,
                    self.config.radial_basis_features,
                )
                for _ in range(self.config.message_passing_layers)
            ]
        )

    def _process(
        self,
        features: Tensor,
        radial: Tensor,
        distance: Tensor,
        pair_mask: Tensor,
        node_mask: Tensor,
    ) -> Tensor:
        del distance
        for block in self.blocks:
            features = block(features, radial, pair_mask, node_mask)
        return features
