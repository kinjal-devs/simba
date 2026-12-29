# SIMBA architecture overview

## Goal

SIMBA is a learning-oriented implementation of a compact language-model stack. It aims to make the interfaces and data flow explicit while keeping the software usable on ordinary hardware where possible.

## Component boundaries

| Component | Responsibility | Planned implementation |
|---|---|---|
| Corpus | Clean, deduplicate, split and document training data | Python |
| Tokenizer | Train and run a byte-aware BPE tokenizer | Python first; native-compatible format |
| Model | Decoder-only transformer and training loop | Python / PyTorch |
| Model format | Versioned tensor and vocabulary container | Documented SIMBA format |
| Native engine | Load validated model files and run inference | C++17 |
| Server | Local HTTP and streaming API | To be selected after engine API stabilizes |
| Clients | CLI, desktop, browser and Android interfaces | Incremental |

## Engineering sequence

1. Establish reproducible builds and automated checks.
2. Specify tokenizer behavior and golden test vectors before training models.
3. Implement a small model and verify training/evaluation behavior.
4. Specify the binary format before writing its reader or quantizer.
5. Build a scalar native reference path and compare it with Python outputs.
6. Add optimized backends only after correctness and benchmarks exist.
7. Add server and client layers after the native engine interface is stable.

## Reference projects

The initial repository audit identified MiniMind as a useful model/training reference, llama2.c as an educational inference reference, GGML/llama.cpp as optional native-runtime references, and PocketPal AI as a mobile integration reference. Any reuse requires a fresh review of the exact source license, dependencies, model-weight license, dataset terms, and attribution obligations before incorporation.

## Important compatibility rule

A tokenizer is part of a model's learned interface. A checkpoint trained with one tokenizer cannot safely be treated as if it used a different tokenizer. SIMBA's tokenizer and model checkpoints must be versioned and tested together.

## Non-goals for M0

M0 does not implement tokenization, training, quantization, model loading, tensor operations, generation, HTTP serving, or mobile UI. The Python and C++ smoke tests only prove that the foundation builds and its test runners work.

## License decision

The repository license has intentionally not been selected in this foundation commit. Before publishing reusable code, choose a project license and add its full license text. Separately record licenses for third-party code, packages, model weights, and datasets; a repository license does not automatically grant rights to those assets.
