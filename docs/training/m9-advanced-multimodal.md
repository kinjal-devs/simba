# M9 — Advanced capabilities and multimodal intelligence

## Advanced capabilities

M9 introduces an allow-listed local tool registry, a bounded agent/tool loop, deterministic calculator and unit-conversion tools, and task-sliced evaluation summaries. The calculator uses an explicit AST allow-list; it does not call eval, execute shell commands, access files, or use the network. The agent runner never executes arbitrary model-generated code and limits tool-loop steps.

Evaluation summaries describe only supplied pre-scored examples. They do not independently establish reasoning correctness, coding quality, or safety.

## Multimodal interface

The multimodal router accepts text, image, and audio inputs, validates modality/MIME pairing, enforces a payload-size limit, and dispatches to explicitly supplied local adapters. It never downloads model weights or sends media to a remote service.

Important limitation: this milestone implements the multimodal contract and tested routing boundary, not bundled image-understanding, speech-recognition, or speech-generation models. A compatible local image/audio model adapter must be installed and supplied by the application before semantic inference is available. No model is downloaded automatically.

## Validation

Run the focused tests with pytest on tests/test_agents.py, tests/test_multimodal_router.py, and tests/test_advanced_eval.py. Passing interface tests do not prove useful language, vision, or speech quality; model-backed held-out evaluation on supported hardware is still required.
