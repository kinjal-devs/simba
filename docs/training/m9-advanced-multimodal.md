# M9 — Advanced capabilities and multimodal intelligence

M9 carries forward the M8 advanced capability foundation and adds a resource-bounded, local-first multimodal boundary for text, image, and audio.

## Advanced capability foundation

The inherited M8 stack provides:
- A bounded agent loop with an explicit local tool allow-list.
- Deterministic calculator and unit-conversion tools.
- Task-labelled generation benchmarks and task-sliced summaries for reasoning, mathematics, coding, and language examples.
- Dataset contamination and tokenizer coverage audits.

Benchmark summaries use exact match and token F1. They are reference-overlap measures, not proof of factuality, robust reasoning, or general coding competence. Meaningful quality claims require independently sourced held-out examples and human review.

## Multimodal contract

MultimodalRouter validates modality/MIME pairing, enforces a configurable payload-size limit, and dispatches to explicitly supplied local adapters.

- Supported input modalities: text, image, and audio.
- Accepted MIME types are explicit and validated before adapter invocation.
- Binary media and text payloads are bounded; the configured limit cannot exceed 32 MiB.
- Adapters are caller-provided and local. The router does not download weights or transmit media to remote services.
- Missing adapters fail closed with a clear error.

## Important implementation boundary

This milestone supplies the advanced capability evaluation foundation and multimodal interface/routing boundary. It does not bundle image-understanding, speech-recognition, or speech-generation model weights. It does not claim semantic image/audio inference or voice generation until compatible local adapters are integrated and evaluated. This avoids hidden downloads, paid services, and unverified device requirements.

## Local model-backed adapters

See [M9 local multimodal backends](m9-local-backends.md) for loopback-only OpenAI-compatible vision, speech-to-text, and text-to-speech adapters. They use installed local model servers and never download weights or send media to remote hosts. Mocked adapter tests verify transport behavior, not semantic model quality.

## Test

Run:

    python -m pytest tests/test_agents.py tests/test_advanced_eval.py tests/test_training_capability.py tests/test_multimodal_router.py tests/test_local_multimodal_http.py -q
