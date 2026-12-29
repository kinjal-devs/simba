# SIMBA M6.3-M6.7 Implementation Plan

> REQUIRED SUB-SKILL: superpowers:executing-plans. Tasks use checkboxes.

**Goal:** Complete local-first pretraining, checkpoint, evaluation, instruction-tuning, and native-export lifecycle.
**Architecture:** Extend simba_core.training and reuse the M1 tokenizer, M2 Transformer/loop, and M3/M4 exporter/runtime.
**Tech Stack:** Python 3.10+, optional PyTorch, pytest, Ruff, C++17/CMake.
**Spec:** docs/superpowers/specs/2026-12-29-simba-m6-training-design.md

## Global Constraints
- Only feat/m6-training-quality; never modify main.
- No paid/cloud dependencies or new mandatory runtime dependencies.
- Preserve .simba v1 and optional PyTorch.
- Never train or tune on the test split.
- Tiny-corpus loss is not proof of general language quality.

## Review Focus
- Empty/short eval split: metrics unavailable, never divide by zero.
- Huge loss: perplexity must not overflow or produce invalid JSON.
- Interrupted save: prior checkpoint remains readable.
- Changed model/data shape on resume: fail clearly.
- Long/empty instruction records: explicit policy; prompt labels never supervised.

## Task 1: M6.3 pretraining hardening
Files: modify simba_core/training/loop.py; tests/test_training.py.
Preserve TrainingConfig, train_one_step, evaluate_loss, train_model. Validate finite/range values and use token-weighted evaluation loss.
- [ ] Add failing tests for invalid numeric settings and uneven evaluation batches.
- [ ] Run targeted tests and verify expected failures.
- [ ] Implement validation and weighted aggregation.
- [ ] Run targeted and full tests.

## Task 2: M6.4 durable checkpoints
Files: modify simba_core/training/checkpoint.py and loop.py; tests/test_training.py.
Keep v1 checkpoint loading compatible; save through a sibling temp file and atomic replace; persist Python/Torch RNG and optimizer/scheduler state.
- [ ] Add failing tests for RNG restore, atomic write, legacy load, incompatible resume.
- [ ] Verify expected failures.
- [ ] Implement checkpoint and resume changes.
- [ ] Run targeted and full tests.

## Task 3: M6.5 evaluation reports
Files: create simba_core/training/evaluation.py, evaluation_cli.py, tests/test_training_evaluation.py; modify __init__.py and pyproject.toml.
API: evaluate_model(model, dataset, batch_size, device) returns JSON-safe loss, perplexity, token_count, batch_count. write_evaluation_report(report, path) writes atomically. CLI only evaluates validation or test.
- [ ] Add failing tests for metrics, empty data, no parameter mutation, JSON output.
- [ ] Verify expected failures.
- [ ] Implement API and CLI.
- [ ] Run targeted and full tests.

## Task 4: M6.6 instruction fine-tuning
Files: create simba_core/training/instructions.py, finetune_cli.py, tests/test_training_instructions.py; modify __init__.py and pyproject.toml.
API: InstructionDataset(records, tokenizer, block_size) accepts instruction/response or prompt/response; prompt labels are -100 and response EOS is supervised. Fine-tuning starts from a compatible checkpoint.
- [ ] Add failing tests for JSONL parsing, formatting, prompt masking, length limits, invalid records.
- [ ] Verify expected failures.
- [ ] Implement dataset and CLI.
- [ ] Run targeted and full tests.

## Task 5: M6.7 export and acceptance
Files: tests/test_m6_export_acceptance.py; docs/training/m6-complete-workflow.md; README.md; modify exporter only if tests require it.
Reuse export_checkpoint; test trained tiny checkpoint, tokenizer match, v1 header, and native parity CI.
- [ ] Add acceptance tests before exporter changes.
- [ ] Verify expected failures.
- [ ] Implement only required checks and docs.
- [ ] Run Ruff, full pytest, CMake build, CTest, and native parity in CI.
- [ ] Update README with accurate status.

## Task 6: final review
- [ ] Review changes against design and plan.
- [ ] Inspect CI for exact branch head.
- [ ] Report implemented, CI-verified, and Termux-pending separately.
- [ ] Leave PRs unmerged and main unchanged.