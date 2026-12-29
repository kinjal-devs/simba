"""Read-only self-diagnostics and controlled verification for SIMBA."""

from simba_core.diagnostics.coverage import measure_coverage_in_temporary_workspace
from simba_core.diagnostics.inspector import inspect_project
from simba_core.diagnostics.investigator import investigate_report
from simba_core.diagnostics.test_gaps import analyze_test_gaps

__all__ = [
    "analyze_test_gaps",
    "inspect_project",
    "investigate_report",
    "measure_coverage_in_temporary_workspace",
]
