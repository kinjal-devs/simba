# SIMBA

SIMBA is a zero-budget project to build a language-model stack: tokenizer, trainable Transformer, portable model artifact, native inference engine, and client/API layer.

## Current status

- M0 foundation, M1 byte-level BPE tokenizer and M2 PyTorch Transformer/training are implemented.
- Self-diagnostics are implemented and locally verified.
- A standalone, standard-library-only deterministic evidence verifier and its smoke tests are implemented on the `feat/deterministic-verification` branch; test execution and worker integration are pending.
- M3/M4 now have an integrated FP32 vertical slice: checkpoint + tokenizer export to a self-contained `.simba` file, strict C++ loading, byte-BPE tokenization, Transformer inference and greedy generation.
- FP16/Q8 quantization, KV cache, SIMD optimization and transport/client integration remain future work.
- No useful general-purpose SIMBA model has been trained yet. Tiny tests validate engineering correctness, not language quality.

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
- `simba-generate` for prompt-to-text and `simba-logits` for parity testing.
- CI compares native C++ logits with PyTorch logits for a deterministic tiny model.

The v1 format currently supports FP32 only. FP16 and Q8 require a versioned storage extension and numerical tests; they are not claimed as implemented.

### Self-diagnostics

- Read-only project inspection, local import checks, test-gap heuristics and disposable-workspace dynamic coverage.
- Diagnostics do not automatically modify source files.

### Deterministic evidence verification

- Standard-library prompt builder plus local Python gate for structured model claims; no additional model, network call or runtime dependency.
- Validates JSON/schema, trusted evidence IDs, exact quotations, typed fact keys/values and canonical statements.
- Fails closed for missing, malformed, stale, superseded, untrusted or unsupported evidence; flags conflicting trusted facts.
- This is a typed-fact verifier, not a general natural-language entailment engine. The current repository has no conversational worker pipeline, so integration is not yet implemented.
- See `docs/architecture/deterministic-verification.md` for the evidence contract, API and limitations.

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

## Native build

Requires C++17 and CMake 3.20+:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
```

See `docs/architecture/simba-binary-format.md` and `docs/architecture/native-runtime.md` for format and runtime details.
