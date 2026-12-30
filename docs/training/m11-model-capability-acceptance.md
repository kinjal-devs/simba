# M11 — Model capability and acceptance

## Purpose

M11 establishes evidence for what SIMBA can actually do. It separates implemented software from a trained model's demonstrated quality. A passing CI run or successful model load is necessary engineering evidence, but it is not proof of useful assistant behavior.

## Repository baseline

The baseline for this milestone is the integrated main commit 77a4ef42a8719bc52699041518ec7ba6b120a142.

Implemented tooling confirmed in the repository:

- M6 corpus preparation, deterministic data splits, training, checkpoint resume, held-out evaluation, fine-tuning and export.
- M7/M8 corpus quality, contamination, tokenizer coverage, task-labelled benchmark, experiment ledger and native inference benchmark.
- M9 tool and multimodal routing foundations.
- M10 local memory, model inventory, diagnostics, evidence verification and explicit OpenAI-compatible provider routing.
- M3/M4 native FP32 inference and incremental KV cache.

The latest Actions runs inspected for the baseline commit completed successfully: Python/C++ CI and the Android ARM64 app build. The Android build is not a physical-device acceptance test.

## Acceptance gates

| Gate | Required evidence | Status at M11 start |
|---|---|---|
| Repository/CI baseline | Main commit and latest CI results identified | PASS |
| Training pipeline | M6 code and reproducible demo workflow present | IMPLEMENTED; demo is not quality proof |
| Held-out dataset | Licensed corpus with non-empty train, validation and test splits; split and contamination audit | PENDING |
| Language quality | Held-out loss/perplexity plus task-labelled generation report and human review | PENDING |
| Provider integration | Explicit adapter test against a live compatible endpoint | CODE PRESENT; LIVE SMOKE PENDING |
| Native performance | Reproducible prompt/context/token settings and benchmark report | TOOL PRESENT; TARGET MEASUREMENT PENDING |
| Android | Install and inference test on a physical target device | PENDING |
| Quantization/SIMD | Versioned format, numerical parity and benchmark evidence | FUTURE WORK |

## Reproducible acceptance sequence

Run from the repository root after installing the training dependencies:

```sh
python -m pip install -e ".[dev,train]"
python -m pytest -q
ruff check .
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
```

Prepare a dataset from documents that SIMBA is legally allowed to use. Keep the test split untouched until final evaluation:

```sh
simba-prepare-data data/corpus --manifest artifacts/dataset-manifest.json --validation-fraction 0.1 --test-fraction 0.1
simba-audit-data data/corpus --validation-fraction 0.1 --test-fraction 0.1 --output artifacts/quality-audit.json
```

Build the tokenizer and loaders from the training split only, train and select checkpoints using validation data, then run the held-out evaluation on the test split. Keep the tokenizer, checkpoint, dataset manifest and reports together. Do not use the test split to tune hyperparameters.

Create a JSONL benchmark with one prompt and reference answer per line, and include a task label where supported:

```json
{"task":"definition","prompt":"What does a tokenizer do?","reference":"A tokenizer converts text into token IDs."}
{"task":"reasoning","prompt":"If a box has 3 rows of 4 items, how many items are there?","reference":"12"}
```

Run the benchmark against the trained checkpoint and preserve the JSON report:

```sh
simba-benchmark artifacts/checkpoint.pt data/benchmark.jsonl --tokenizer artifacts/tokenizer.json --max-new-tokens 64 --output artifacts/benchmark.json
simba-capability-audit --training-corpus data/train --evaluation-corpus data/test --tokenizer artifacts/tokenizer.json --benchmark-report artifacts/benchmark.json --output artifacts/capability-audit.json
```

The capability-audit command accepts separate training and evaluation corpus paths. The dataset preparation command writes a manifest; it does not materialize split directories. Build the data/train and data/test inputs from the manifest's recorded document membership before running the contamination audit, and preserve the manifest with the report. If your corpus is supplied as a single file, create the split-specific input files from the recorded membership rather than passing the same unsplit corpus to both audit arguments. Exact match and token F1 are diagnostic metrics, not a full measure of correctness, helpfulness, reasoning or safety. Add human-reviewed examples and record failure categories.

## External provider smoke test

The OpenAI-compatible adapter is explicitly configured and does not start a server or download a model. For a live test, run a separately installed compatible inference server, then configure its base URL and model name in the provider example documented in [model providers](../architecture/model-providers.md). Keep the endpoint on loopback for local tests; never commit credentials. A live test is only valid when the request and response are captured as a reproducible test result.

For a free, reproducible first live test, follow [M11 Colab live provider smoke test](m11-colab-live-provider-smoke.md). It starts the official llama.cpp server and SIMBA adapter in the same Colab runtime, uses the official Qwen3-0.6B GGUF baseline, and does not expose a public endpoint. The notebook run itself is still pending; adding the procedure is not evidence of a live pass.

A GGUF model served by llama.cpp is not a native .simba model. It is a separate provider backend. Do not report it as evidence that SIMBA's own training pipeline produced that model.

## Release decision

M11 may be marked accepted only when:

1. The training, validation and test datasets are non-empty, licensed and auditable.
2. The held-out evaluation report and generation benchmark are reproducible.
3. Human review records factual, instruction-following, refusal/safety and language-quality failures.
4. The exact model artifact, tokenizer, configuration, dataset manifest and SHA-256 hashes are archived.
5. Provider and device checks are labelled separately from native SIMBA model quality.

Until these gates are met, SIMBA's infrastructure can be described as implemented, but general-purpose model quality remains unverified.
