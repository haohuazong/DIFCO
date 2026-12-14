"""Configuration of cable objectives used by farm optimisation."""

from dataclasses import dataclass
from typing import Literal, TypeAlias

CableConstraintMode: TypeAlias = Literal[
    "upper_bound",
    "weighted_objective",
    "lcoe_component",
]
CableBackend: TypeAlias = Literal["smooth_mst", "selected_gnn", "gnn"]

# ``selected_gnn`` is the canonical learned-backend name.  ``gnn`` remains an
# alias for existing run configurations and resolves to the same registry
# checkpoint at ``models/cable_length/model.pt``.
LEARNED_CABLE_BACKENDS = frozenset({"selected_gnn", "gnn"})


@dataclass(frozen=True)
class CableConstraintParameters:
    """Optional rotor-normalized differentiable cable-length term.

    ``smooth_mst`` is the analytical default.  Set ``backend="selected_gnn"``
    to use the validation-selected cable-length GNN stored in the local
    ``models/cable_length`` registry.  The legacy
    ``backend="gnn"`` spelling is an equivalent alias.
    """

    enabled: bool = False
    backend: CableBackend = "smooth_mst"
    mode: CableConstraintMode = "upper_bound"
    maximum_length_fraction_of_initial: float = 0.95
    objective_weight: float = 0.05
    audit_interval: int = 10
    maximum_surrogate_relative_error: float = 0.05
    smooth_mst_temperature_d: float = 0.5
