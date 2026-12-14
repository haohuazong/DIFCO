"""Differentiable fatigue loads and detached engineering audits.

Imports are resolved lazily so the independent CCBlade oracle can read the
V80 YAML in a WISDEM-only environment that does not install PyTorch.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORT_MODULES = {
    "BEMResult": ".types",
    "DifferentiableBEM": ".bem",
    "FatigueAuditResult": ".audit",
    "FatigueLoadModel": ".model",
    "AzimuthTimedKaimalHistory": ".turbulence",
    "FilteredKaimalHistory": ".turbulence",
    "FatigueResult": ".types",
    "LoadConstraintParameters": ".config",
    "OperatingSchedule": ".data",
    "V80AerodynamicData": ".data",
    "V80LoadData": ".model",
    "audit_fatigue_result": ".audit",
    "damage_equivalent_load": ".audit",
    "fatigue_root_moment_del_nm": ".audit",
    "generate_filtered_kaimal_history": ".turbulence",
    "generate_azimuth_timed_kaimal_history": ".turbulence",
    "maximum_projected_root_del_nm": ".screening_del",
    "rainflow_ranges_and_counts": ".audit",
}


def __getattr__(name: str) -> Any:
    """Load public objects on first access without imposing optional runtimes."""

    try:
        module_name = _EXPORT_MODULES[name]
    except KeyError as error:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value

__all__ = [
    "BEMResult",
    "DifferentiableBEM",
    "FatigueAuditResult",
    "FatigueLoadModel",
    "AzimuthTimedKaimalHistory",
    "FilteredKaimalHistory",
    "FatigueResult",
    "LoadConstraintParameters",
    "OperatingSchedule",
    "V80AerodynamicData",
    "V80LoadData",
    "audit_fatigue_result",
    "damage_equivalent_load",
    "fatigue_root_moment_del_nm",
    "generate_filtered_kaimal_history",
    "generate_azimuth_timed_kaimal_history",
    "maximum_projected_root_del_nm",
    "rainflow_ranges_and_counts",
]
