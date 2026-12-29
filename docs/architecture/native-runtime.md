# SIMBA Native Runtime (M3 + M4)

## Current vertical slice

SIMBA now has a connected FP32 reference path:

1. Train a decoder-only Transformer in PyTorch.
2. Export the checkpoint plus matching byte-BPE merge table into one self-contained .simba file.
3. Load and validate that file in the standalone C++17 runtime.
4. Run the same Transformer operations and greedily generate tokens.

The C++ runtime implements token embedding, RMSNorm, RoPE, grouped-query causal attention, SwiGLU, residual connections and vocabulary logits. It includes a byte-level BPE encoder/decoder and does not link to Python or PyTorch.

## Build on Termux

Install the native compiler and CMake using Termux packages, then from the repository root:

```sh
pkg install clang cmake make
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
```

## Export and run

After training a checkpoint with a tokenizer whose vocabulary matches the model:

```sh
python -m simba_core.export.binary artifacts/simba_checkpoint.pt --tokenizer artifacts/simba_tokenizer.json --output artifacts/model.simba
./build/simba-generate artifacts/model.simba "Hello" 32
```

For raw logits from token IDs:

```sh
./build/simba-logits artifacts/model.simba 76 73 77 68 69
```

## Numerical acceptance

The CI native parity test exports a deterministic tiny PyTorch model, runs the C++ logits executable on the same token IDs, and compares logits with PyTorch within FP32 tolerance. This is the cross-language correctness gate for the reference engine.

## Scope and limitations

Version 1 stores FP32 weights only. FP16 and Q8 are not yet implemented; they are intentionally deferred until FP32 parity is stable. The C++ engine now has an incremental per-layer KV cache for generation. The full-context `logits` path remains available as a correctness reference; `logits_cached` and `simba-logits --cached` exercise incremental prefill. When the context window fills, generation rebuilds the cache from the retained sliding window. SIMD kernels, memory mapping, and sampling controls are still deferred. This is a correctness-first scalar engine, not yet a performance-optimized mobile runtime.

## Tokenizer parity and UTF-8 output

The native `simba-tokenizer` utility exposes the runtime's tokenizer for parity checks:

```sh
./build/simba-tokenizer artifacts/model.simba encode "SIMBA — नमस्ते 🙂"
./build/simba-tokenizer artifacts/model.simba decode 0 1 2 3 83 73
```

The `encode` mode prints token IDs. The `decode` mode prints the exact decoded bytes as hexadecimal, so tests can compare byte-for-byte with Python without terminal encoding changing the result. Special-token behavior matches the Python tokenizer: PAD/BOS/EOS are skipped and UNK emits the UTF-8 replacement character.

Raw `Runtime::decode` intentionally preserves arbitrary bytes. The user-facing `Runtime::generate` path validates the completed byte stream and replaces malformed or incomplete UTF-8 sequences with U+FFFD. Validation happens after generation, so a multi-byte character split across token boundaries is not prematurely damaged.


## KV cache verification

The native runtime smoke test compares cached and full-context logits for every prefix of a mixed UTF-8 prompt. The Python/C++ acceptance script checks cached logits against both the native reference and PyTorch, then compares cached native generation with uncached PyTorch greedy generation across a context-window rollover.
