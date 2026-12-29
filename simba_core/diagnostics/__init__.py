"""Read-only self-diagnostics and controlled verification for SIMBA."""

from simba_core.diagnostics.inspector import inspect_project
from simba_core.diagnostics.investigator import investigate_report

__all__ = ["inspect_project", "investigate_report"]
