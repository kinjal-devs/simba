# M9 — Multimodal Intelligence

M9 defines a resource-bounded, local-first input boundary for text, image, and audio modalities. MultimodalRouter validates modality/MIME pairing, enforces a configurable payload-size limit, and dispatches to explicitly supplied local adapters.

## Contract

- Supported modalities: text, image, and audio.
- Accepted MIME types are explicit and validated before adapter invocation.
- Binary media and text payloads are bounded; the configured limit cannot exceed 32 MiB.
- Adapters are caller-provided and local. The router does not download weights or transmit media to remote services.
- Missing adapters fail closed with a clear error.

## Important implementation boundary

This milestone supplies the multimodal interface and tested routing boundary. It does not bundle image-understanding, speech-recognition, or speech-generation model weights, and it does not claim semantic image/audio inference until compatible local adapters are integrated and evaluated. This avoids hidden downloads, paid services, and unverified device requirements.

## Test

Run: python -m pytest tests/test_multimodal_router.py -q
