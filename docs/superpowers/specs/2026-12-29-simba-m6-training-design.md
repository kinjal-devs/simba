# SIMBA M6.3-M6.7 Design

## Intent
Complete the local-first training lifecycle: pretrain the decoder-only Transformer, resume safely, evaluate on untouched held-out data, fine-tune on instruction/response examples, and export a model accepted by the native runtime.

## Goals
- Reuse the existing PyTorch Transformer, AdamW/cosine loop, checkpoint helpers, tokenizer, and v1 FP32 exporter.
- Make training reproducible and checkpoint writes atomic; validate resume compatibility and preserve RNG state.
- Produce machine-readable validation/test reports without using test data for training or tuning.
- Add supervised instruction fine-tuning that masks prompt tokens from the loss.
- Document the end-to-end corpus-to-native workflow.
- Keep PyTorch optional; runtime stays dependency-free.

## Non-goals
- No claim that a tiny seed corpus creates a general-purpose assistant.
- No distributed training, cloud APIs, paid services, quantization, or architecture redesign.
- No change to the .simba v1 layout unless acceptance finds a concrete incompatibility.

## Constraints
- Work only on feat/m6-training-quality; do not modify main or merge any PR.
- Python 3.10+; optional PyTorch; Termux/CPU-friendly defaults; no network dependency.
- Preserve existing public APIs and test each new behavior.

## Approaches
1. Replace the trainer: rejected because M2 loop/checkpoint/export already exist and a rewrite increases risk.
2. Harden and compose existing primitives: selected because it preserves model/native parity contracts while filling M6 gaps.
3. Add a third-party trainer: rejected because it adds dependencies and undermines the local-first workflow.

## Design
- M6.3: strengthen config validation, training/evaluation accounting, reproducibility, and epoch reports.
- M6.4: atomic checkpoints; persist/restore Python and Torch RNG plus optimizer/scheduler state; validate resume metadata.
- M6.5: held-out evaluation API/CLI with token-weighted loss, perplexity, counts, and atomic JSON reports.
- M6.6: deterministic instruction dataset; mask prompt labels with -100; fine-tune from a compatible checkpoint.
- M6.7: validate tokenizer/model vocabulary, export final checkpoint, and run native loader/parity acceptance.

## Acceptance
- Tests cover invalid configs, non-finite metrics, atomic checkpoint behavior, resume, evaluation, instruction masking, and export compatibility.
- Ruff and full pytest pass.
- CMake/CTest and Python-C++ parity pass in CI; Termux runs the same checks.
- Quality claims are based only on actual held-out metrics; engineering tests do not imply language competence.