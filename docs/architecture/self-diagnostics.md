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
