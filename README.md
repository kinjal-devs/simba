# SIMBA

SIMBA is an independent, zero-budget software project to build and understand a language-model stack: tokenizer, trainable transformer, model format, native inference engine, and application/API layer.

> **Status:** M0 foundation, M1 reference tokenizer, and M2 reference Transformer/training implementation are committed. M1 has passed local tests and lint. M2 local verification is being completed; no useful general-purpose model has been trained.

## Project principles

- Keep the core architecture understandable and testable.
- Prefer free and locally runnable tools; no paid API is required.
- Treat upstream repositories as references or optional components, not as unreviewed code to copy.
- Track licenses for code, dependencies, model weights, and datasets separately.
- Build a correct scalar reference implementation before performance-specific kernels.
- Keep the Python training path separate from the native inference runtime.
- Self-diagnostics are read-only by default; source changes always require explicit approval.

## Planned engineering chain

1. **Corpus and tokenizer** — data preparation, BPE training, encoding and decoding.
2. **Transformer and training** — small decoder-only model, training and evaluation.
3. **Model format and quantization** — documented `.simba` format, exporter, strict reader.
4. **Native inference** — portable C++ reference engine, then optional acceleration.
5. **Transport and clients** — local HTTP/SSE API and client integrations.

## Current implementation

### M0 — Engineering foundation

- Python package metadata and pytest configuration
- CMake-based C++ smoke target
- GitHub Actions checks for Python and C++
- Architecture notes and contribution guidance

### M1 — Byte-level BPE tokenizer

- Dependency-free byte vocabulary with 256-byte fallback
- Deterministic BPE merge training and tie-breaking
- UTF-8 encode/decode with optional BOS/EOS
- Versioned JSON tokenizer save/load with merge-graph validation
- UTF-8 corpus loading, exact deduplication and deterministic train/validation split
- `simba-tokenizer-train` command-line entry point
- Unit tests for Unicode, round trips, deterministic training, persistence and invalid input

M1 passed local verification: 11 tests, Ruff lint, and a sample tokenizer-training run (295 vocabulary tokens, 35 learned merges). It has not yet been benchmarked on large corpora or ported to C++.

### M2 — Transformer and training

- Configurable decoder-only Transformer with RoPE, RMSNorm, causal GQA/MHA and SwiGLU
- Next-token token-window dataset using the M1 tokenizer IDs
- PyTorch training loop with AdamW, gradient clipping and optional validation loss
- Versioned model checkpoint save/load, including optimizer state and resume support
- `simba-train` CPU-capable command-line entry point
- Tests for causal behavior, loss, parameter updates, and checkpoint save/resume

M2 code is committed. Local Windows verification exposed and corrected a tiny test-model GQA configuration mismatch; rerun the complete suite before marking M2 verified. A tiny training run validates plumbing only, not model quality.

### Self-Diagnostic & Improvement Engine — initial foundation

- Read-only Python syntax, project structure, dependency declaration, tests and documentation inspection
- Findings classified by severity and category, with evidence and recommendations
- Local append-only history with recurring finding counts
- Disposable-copy pytest verification with timeout and captured output
- JSON diagnostic reports; no source patching or automatic healing
- Explicit limitation notices where reasoning quality and runtime performance need real benchmarks

Run a read-only scan:

```bash
simba-diagnose
```

Run the scan and test suite in a disposable workspace copy:

```bash
simba-diagnose --verify
```

By default reports and history are written under `.simba/diagnostics/`. This folder is local and ignored by Git. The verification workspace is temporary and deleted afterward. **It is not an OS security sandbox**: child processes run with the current user's permissions and may access the network. Only run verification on trusted project code. The engine never edits source code.

## Build and test

Requires Python 3.10 or newer.

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check .
```

For Transformer training, install the optional PyTorch dependency:

```bash
python -m pip install -e ".[dev,train]"
```

### Train a tokenizer

Place UTF-8 `.txt` files in a directory, then run:

```bash
simba-tokenizer-train ./data/processed --output ./artifacts/simba_tokenizer.json --vocab-size 2048
```

The command creates a JSON tokenizer file. The trainer starts with 260 fixed IDs (four special tokens and 256 byte tokens); learned merges are added until the vocabulary target or minimum-frequency stopping condition is reached.

### Train a tiny Transformer

After creating the tokenizer artifact, run:

```bash
simba-train ./data/processed --tokenizer ./artifacts/simba_tokenizer.json --output ./artifacts/simba_checkpoint.pt --epochs 1 --block-size 64 --batch-size 2 --d-model 64 --layers 2 --heads 4 --device cpu
```

The corpus must contain at least `block_size + 1` training tokens. Start with small values on CPU. Larger models and longer training require hardware-specific benchmarking. The checkpoint is a PyTorch training artifact, not the future portable `.simba` inference format. To continue a run, pass `--resume-from ./artifacts/simba_checkpoint.pt` and set `--epochs` to the desired total epoch count.

### C++

Requires a C++17 compiler and CMake 3.20 or newer.

```bash
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build --output-on-failure
```

## Roadmap

See [docs/architecture/overview.md](docs/architecture/overview.md), [docs/architecture/tokenizer.md](docs/architecture/tokenizer.md), and [docs/architecture/transformer-training.md](docs/architecture/transformer-training.md). Work is added in small, independently tested components. Planned features are not considered implemented until their tests pass and their documentation is updated.
