from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    """Architecture settings for the masked complete-graph network."""

    hidden_features: int = 64
    message_passing_layers: int = 3
    radial_basis_features: int = 16
    attention_heads: int = 4
    maximum_log_distance: float = 4.5
    initial_tree_temperature: float = 60.0
    maximum_edge_logit: float = 0.25
    laplacian_regularization: float = 1.0e-12
