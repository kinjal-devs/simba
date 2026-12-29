# SIMBA Self-Diagnostic & Improvement Engine

## Safety contract

The diagnostic engine is read-only with respect to source code. It may write JSON reports and local diagnostic history under `.simba/diagnostics/`. It does not apply patches, install dependencies, update packages, or delete project files. Every source change requires separate, explicit user approval.

## Initial capabilities

- **Inspector:** inventories Python files, parses Python syntax, reads declared dependencies, and checks for tests, CI and architecture documentation.
- **Classifier:** emits stable finding codes, severity, category, evidence and a recommendation.
- **Diagnostic memory:** appends timestamped finding-code snapshots and reports recurring codes.
- **Verifier:** copies the package, tests and project configuration to a temporary directory, then runs the current interpreter's pytest there with a timeout.
- **Report writer:** emits machine-readable JSON for later tooling.

## Usage

```bash
simba-diagnose
simba-diagnose --verify
simba-diagnose --root . --report .simba/diagnostics/latest.json --history .simba/diagnostics/history.json
```

## Verification isolation limitation

The verifier uses a disposable workspace copy to avoid test artifacts modifying the checkout. This is **not** a security boundary: subprocesses retain the current user's permissions and may access the network. It does not claim container-grade isolation. Use it only with trusted source code. A later hardened verifier should use an OS-level sandbox or a restricted container where available, without making that a mandatory paid dependency.

## Current inspection limits

Static inspection cannot establish semantic correctness, security, model reasoning quality, or runtime performance. The engine therefore reports reasoning-quality and performance measurement as outstanding rather than inventing scores. Proper evaluation requires a versioned benchmark, repeatable prompts/tasks, scoring criteria, hardware metadata and regression thresholds.

## Planned extensions

1. Dependency vulnerability and compatibility auditing using locally available package metadata and optional free advisory feeds.
2. Architecture/import graph and API-contract checks.
3. Test-gap analysis, deterministic test-plan generation and approval-gated generated tests.
4. Reasoning-quality evaluation against human-reviewed fixtures.
5. Performance profiling with reproducible workloads and baseline comparisons.
6. Root-cause correlation across failure history.
7. Proposed patch bundles with diffs, pre-change snapshots, explicit approval and post-approval rollback support.

No planned extension may bypass the read-only default or the explicit approval gate for source modifications.


## Exact code-level diagnostics (schema v2)

The inspector now checks every discovered Python file, including tests, and reports syntax failures with repository-relative file path, line, column and source line. It also detects unresolved relative/absolute imports that point into packages present in the repository. These are deterministic static findings; they do not prove that every import or runtime behavior is correct.

When `--verify` runs pytest, the verifier additionally extracts each failure's test ID, last traceback frame, repository-relative file, line, exception and message. The full captured stdout/stderr remains in the report. This is observed failure evidence, not an automatic claim that the last frame is the underlying root cause.

## How to read the results

- `file`, `line`, `column` and `source_line` point to the detected code location when available.
- `confidence` describes confidence in the detection, not confidence in a proposed fix.
- `root_cause_status=evidence_captured_needs_review` means SIMBA has captured a reproducible failure location and exception but has not proven the underlying cause.
- Findings without a source location are project-level checks or limitations, not line-level code defects.

The next investigation layer can correlate call paths, recent changes and repeated failures to propose a root cause. That conclusion must cite evidence and remain marked as a hypothesis until a targeted test confirms it.


## Root-cause investigation (schema v1)

Run `simba-diagnose --investigate` to add an evidence-based investigation section to the JSON report. Combine it with `--verify --investigate` to inspect captured pytest failures as well.

The investigator uses deterministic rules for known static findings, reads the existing finding-code history to identify recurrence, and classifies test failure mechanisms. It records evidence, confidence, a recommended next step and an explicit status. For example, a parser-reported syntax error is a detected cause; an assertion mismatch is only a failure mechanism because the implementation, expectation or fixture data could be wrong.

The investigator is read-only. It does not execute tests, inspect arbitrary files beyond the supplied report/history, call external services, edit source, install packages or generate patches. Its conclusions are limited to evidence already present in the report and local history. A traceback frame is not automatically treated as the upstream root cause.


## Test Gap Analysis (schema v1)

Run `simba-diagnose --test-gaps` to add a `test_gap_analysis` section to the JSON report. It scans Python source and test ASTs without importing or executing project modules. It identifies modules with no matching test import/filename and public functions or methods without a directly named `test_<name>` test in a related file.

These are intentionally low-confidence candidates. Indirect tests, parameterized tests, fixtures, generated tests and behavior covered under different names can be missed by the heuristic. It does not calculate line or branch coverage. Use a dynamic coverage tool for measured coverage and review every candidate before treating it as a real gap. The analyzer is read-only and never creates tests or edits source.


## Dynamic Coverage Analysis (schema v1)

Install development dependencies, including coverage.py, then run:

```bash
python -m pip install -e ".[dev]"
simba-diagnose --coverage
simba-diagnose --verify --investigate --test-gaps --coverage
```

Coverage runs pytest in a disposable copy of the project with coverage.py line and branch measurement enabled for `simba_core`. The JSON report includes aggregate percentages and per-file missing line numbers and branch arcs. Coverage is execution evidence, not proof of correctness: unexecuted code may still be tested indirectly in other workflows, and executed code may still be incorrect. Tests execute with the current user's permissions; the temporary workspace is not a security sandbox.
