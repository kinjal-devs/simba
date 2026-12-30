# SIMBA

SIMBA is a zero-budget project to build a language-model stack: tokenizer, trainable Transformer, portable model artifact, native inference engine, and client/API layer.

## Current status

- M0 foundation, M1 byte-level BPE tokenizer and M2 PyTorch Transformer/training are implemented.
- Self-diagnostics are implemented and locally verified.
- M3/M4 provide an integrated FP32 vertical slice: checkpoint + tokenizer export to a self-contained `.simba` file, strict C++ loading, byte-BPE tokenization, Transformer inference, KV cache, UTF-8-safe generation and Python/C++ parity.
- M5 transport/client work is on the `feat/m5-transport-client` branch: local HTTP/SSE API, C ABI, browser client and optional Android JNI bridge. Termux server/native checks are verified; Android NDK app integration remains unverified.
- FP16/Q8 quantization and SIMD optimization remain future work.
- M6 training pipeline (corpus preparation through checkpointing, evaluation, fine-tuning and export) is implemented and its tiny CPU workflow has been exercised. A genuinely held-out corpus evaluation and useful language quality remain pending.
- M7 adds corpus/tokenizer audits, generation benchmarks, validation-selected best checkpoints, an experiment ledger and reproducible release-candidate packaging. Validation is in progress.

## Project principles

- Free/local-first; no paid API is required.
- Correct scalar reference before optimization.
- Python trains; the standalone C++ runtime does not depend on Python or PyTorch.
- Tests and numerical parity are required before declaring the native engine reliable.
- Self-diagnostics are read-only by default; source changes require explicit approval.

## Implemented components

### M1 — Byte-level BPE

- Dependency-free byte vocabulary with 256-byte fallback and special tokens.
- Deterministic BPE training, UTF-8 encode/decode and validated JSON persistence.
- Corpus loading, exact deduplication and deterministic train/validation splitting.

### M2 — Transformer and training

- Decoder-only Transformer with RoPE, RMSNorm, causal GQA/MHA and SwiGLU.
- PyTorch training with AdamW, gradient clipping, cosine scheduling, loss/perplexity reporting and checkpoint resume.
- Deterministic greedy reference generation.

### M3/M4 — Binary artifact and native inference

- Version-1 little-endian `.simba` format with model configuration, embedded BPE merges and named FP32 tensors.
- Python checkpoint exporter; verifies tokenizer vocabulary matches model vocabulary.
- C++17 strict reader validates magic, version, dimensions, tensor sizes, duplicate names, truncation and non-finite weights.
- C++ byte-BPE encoder/decoder and reference Transformer: embedding, RMSNorm, RoPE, GQA causal attention, SwiGLU and logits.
- `simba-generate` for prompt-to-text, `simba-logits` for parity testing, and `libsimba` shared C ABI for native integration.
- KV cache with incremental generation, context-window rollover and cached-vs-reference parity checks.
- UTF-8-safe streamed output with callback cancellation.
- CI compares native C++ logits with PyTorch logits for a deterministic tiny model.

### M5 — Transport and clients (implementation in progress)

- Standard-library local HTTP server with health, model-list, generation and OpenAI-style completion/chat endpoints.
- Server-Sent Events streaming; client disconnects propagate cancellation into the native generation loop.
- Local model load/reload lifecycle and bearer authentication when binding beyond loopback.
- Local browser chat page, C ABI and optional Android NDK/JNI wrapper.
- Offline after the source, native library, Python runtime and `.simba` model are installed; no cloud API required.

The v1 format currently supports FP32 only. FP16 and Q8 require a versioned storage extension and numerical tests; they are not claimed as implemented.

### Self-diagnostics

- Read-only project inspection, local import checks, test-gap heuristics and disposable-workspace dynamic coverage.
- Diagnostics do not automatically modify source files.


### Deterministic evidence verification

- Standard-library prompt builder and independent Python gate for structured model claims.
- Checks evidence IDs, trust/expiry/supersession, exact quotations, typed fact keys and canonical statements; rejects unsupported claims and reports conflicts.
- This is a typed-fact verifier, not general natural-language entailment. Wiring it into a conversational worker remains future work.
- See `docs/architecture/deterministic-verification.md`.

### M10 — Local platform services

- Namespaced SQLite memory with persistence and TTL, local `.simba` model inventory with SHA-256 integrity checks, and read-only platform diagnostics.
- Composes existing retrieval, tools, multimodal routing and model inventory; no paid service or network access is required.
- Device acceptance and useful-model quality still require separate validation.

## Install and test (Termux)

```sh
pkg install python clang cmake make
python -m pip install -e ".[dev,train]"
python -m pytest -q
ruff check .
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
```

## Train, export and run

For a complete small Termux training walkthrough using the included seed corpus, see [First trained SIMBA demonstration model](docs/training/first-model.md). This produces a limited demo model, not a general-purpose assistant.


Prepare a reproducible dataset manifest from local TXT, JSON or JSONL files:

```sh
simba-prepare-data data/corpus --manifest artifacts/dataset-manifest.json --validation-fraction 0.05 --test-fraction 0.05
```

See [M6.1 dataset preparation](docs/training/m6-dataset-pipeline.md) for supported formats and guarantees. M6.1 corpus preparation and M6.2 tokenizer/data-loader integration are implemented and Termux-verified.

Prepare the tokenizer from the training split only, then build deterministic training/validation/test token windows and loaders:

```sh
simba-tokenize-data data/corpus --tokenizer-output artifacts/simba_tokenizer.json --vocab-size 512 --block-size 64 --batch-size 2
```

See [M6.2 tokenizer and data-loader integration](docs/training/m6-tokenizer-loader.md) for leakage safeguards and the Python API. See [M6.3-M6.7 complete workflow](docs/training/m6-complete-workflow.md) for pretraining, resume, held-out evaluation, instruction fine-tuning, and native acceptance. See [M7 quality workflow](docs/training/m7-quality-workflow.md) for audits, generation benchmarks, experiment tracking and release packaging.

Train a tokenizer from UTF-8 text files:

```sh
python -m simba_core.tokenizer.cli ./data/processed --output ./artifacts/simba_tokenizer.json --vocab-size 512
```

Train a small model with the same tokenizer vocabulary:

```sh
python -m simba_core.training.cli ./data/processed --tokenizer ./artifacts/simba_tokenizer.json --output ./artifacts/simba_checkpoint.pt --epochs 1 --block-size 32 --batch-size 2 --d-model 32 --layers 1 --heads 2 --device cpu
```

Export and generate:

```sh
python -m simba_core.export.binary ./artifacts/simba_checkpoint.pt --tokenizer ./artifacts/simba_tokenizer.json --output ./artifacts/model.simba
./build/simba-generate ./artifacts/model.simba "Hello" 32
```

The corpus must contain at least `block_size + 1` training tokens. Tiny CPU runs are for pipeline validation only. Larger training workloads require hardware and dataset benchmarking.

Serve the exported model locally (after building the native library):

```sh
python -m simba_core.server --model ./artifacts/model.simba --library ./build/libsimba.so
```

Open `http://127.0.0.1:8787` for the local browser client. See `docs/architecture/transport-client.md` for API and streaming details.

Create an offline ZIP containing the model, native library, local server and browser client:

```sh
python -m simba_core.bundle --model ./artifacts/model.simba --library ./build/libsimba.so --output ./artifacts/simba-offline.zip
```

## Native build

Requires C++17 and CMake 3.20+:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
```

See `docs/architecture/simba-binary-format.md` and `docs/architecture/native-runtime.md` for format and runtime details.
