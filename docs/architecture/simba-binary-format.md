# SIMBA Binary Model Format v1

The .simba file is a little-endian, self-contained inference artifact. Version 1 is the correctness/reference format and stores weights as IEEE-754 FP32.

## Layout

1. 8-byte magic: SIMBA01 followed by a null byte.
2. u32 format version (1).
3. Seven u32 values: vocabulary size, context length, model width, layer count, query-head count, KV-head count, BPE merge count.
4. f32 RoPE theta.
5. merge_count pairs of u32 child token IDs. Merge IDs are implicit, starting at 260.
6. u32 tensor count.
7. For each tensor: u16 UTF-8 name length, name bytes, u8 rank, rank dimensions as u32, u64 payload length, then contiguous little-endian FP32 values.

Tensor names and shapes match Python SIMBATransformer.state_dict(). The embedded BPE merge table uses M1 byte-token IDs, so the runtime does not need a separate tokenizer file.

## Safety and compatibility

Readers validate magic, version, dimensions, tensor rank, payload size, arithmetic overflow, duplicate names, expected tensor names/shapes, and truncation before using weights. Unsupported versions fail closed. Files are intended for trusted local storage; successful parsing is not proof that a model is useful or safe.

## Precision roadmap

Version 1 deliberately uses FP32 as the numerical reference. FP16 and blockwise Q8 are planned compatible storage encodings; they are not silently approximated in v1. The exporter currently emits FP32 only. Quantized encodings require a versioned extension and comparison against FP32 logits before being enabled by default.
