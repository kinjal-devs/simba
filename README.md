# SIMBA

SIMBA is an independent, zero-budget software project to build and understand a language-model stack: tokenizer, trainable transformer, model format, native inference engine, and application/API layer.

> **Status:** Foundation only. No tokenizer, trained model, model format, or inference engine is implemented yet.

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

## Current foundation

- Python package metadata and pytest configuration
- CMake-based C++ smoke target
- GitHub Actions checks for Python and C++
- Architecture notes and contribution guidance

## Build and test

### Python

Requires Python 3.10 or newer.

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

### C++

Requires a C++17 compiler and CMake 3.20 or newer.

```bash
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build --output-on-failure
```

## Roadmap

See [docs/architecture/overview.md](docs/architecture/overview.md). Work is added in small, independently tested components. Planned features are not considered implemented until their tests pass and their documentation is updated.
