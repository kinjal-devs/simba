# SIMBA

SIMBA is an independent, zero-budget software project to build and understand a language-model stack: tokenizer, trainable transformer, model format, native inference engine, and application/API layer.

> **Status:** M0 foundation and M1 reference tokenizer are implemented. No transformer has been trained, and no model format or inference engine is implemented yet.

## Project principles

- Keep the core architecture understandable and testable.
- Prefer free and locally runnable tools; no paid API is required.
- Treat upstream repositories as references or optional components, not as unreviewed code to copy.
- Track licenses for code, dependencies, model weights, and datasets separately.
- Build a correct scalar reference implementation before performance-specific kernels.
- Keep the Python training path separate from the native inference runtime.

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

M1 is a reference implementation. It has not yet been benchmarked on large corpora or ported to C++.

## Build and test

Requires Python 3.10 or newer.

```bash
python -m pip install -e ".[dev]"
python -m pytest
ruff check .
```

### Train a tokenizer

Place UTF-8 `.txt` files in a directory, then run:

```bash
simba-tokenizer-train ./data/processed --output ./artifacts/simba_tokenizer.json --vocab-size 2048
```

The command creates a JSON tokenizer file. The trainer starts with 260 fixed IDs (four special tokens and 256 byte tokens); learned merges are added until the vocabulary target or minimum-frequency stopping condition is reached.

### C++

Requires a C++17 compiler and CMake 3.20 or newer.

```bash
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build --output-on-failure
```

## Roadmap

See [docs/architecture/overview.md](docs/architecture/overview.md) and [docs/architecture/tokenizer.md](docs/architecture/tokenizer.md). Work is added in small, independently tested components. Planned features are not considered implemented until their tests pass and their documentation is updated.
