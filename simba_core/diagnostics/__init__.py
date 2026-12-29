"""Read-only self-diagnostics and controlled verification for SIMBA."""

from simba_core.diagnostics.inspector import inspect_project
from simba_core.diagnostics.investigator import investigate_report
from simba_core.diagnostics.test_gaps import analyze_test_gaps

__all__ = ["inspect_project", "investigate_report", "analyze_test_gaps"]
