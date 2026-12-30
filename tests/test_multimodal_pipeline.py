import pytest

from simba_core.multimodal.pipeline import CrossModalAssistant
from simba_core.multimodal.router import MediaInput, MultimodalRouter


class FakeAdapter:
    def __init__(self, name, modality, result):
        self.name, self.modality, self.result = name, modality, result

    def process(self, item):
        return self.result


def test_cross_modal_pipeline_combines_image_audio_and_question():
    router = MultimodalRouter([
        FakeAdapter("vision-fixture", "image", "A bus stop sign."),
        FakeAdapter("speech-fixture", "audio", "The speaker says turn left."),
    ])
    captured = {}
    assistant = CrossModalAssistant(router, lambda prompt: captured.setdefault("prompt", prompt) or "The route turns left at the bus stop.")
    # The callback above returns the prompt; use a regular callback to verify final answer.
    assistant = CrossModalAssistant(router, lambda prompt: (captured.update(prompt=prompt) or "Turn left at the bus stop."))
    result = assistant.answer(
        "What should I do?",
        image=MediaInput("image", "image/png", b"image"),
        audio=MediaInput("audio", "audio/wav", b"audio"),
    )
    assert result.answer == "Turn left at the bus stop."
    assert result.modalities == ("image", "audio")
    assert "A bus stop sign." in captured["prompt"]
    assert "The speaker says turn left." in captured["prompt"]


def test_cross_modal_pipeline_requires_valid_inputs_and_bounded_context():
    router = MultimodalRouter([FakeAdapter("vision", "image", "x" * 300)])
    assistant = CrossModalAssistant(router, lambda prompt: "answer", max_context_chars=256)
    with pytest.raises(ValueError):
        assistant.answer(" ")
    with pytest.raises(ValueError):
        assistant.answer("question", image=MediaInput("audio", "audio/wav", b"x"))
    with pytest.raises(ValueError):
        assistant.answer("question", image=MediaInput("image", "image/png", b"x"))


def test_cross_modal_pipeline_fails_on_empty_model_output():
    router = MultimodalRouter([FakeAdapter("vision", "image", "A tree.")])
    assistant = CrossModalAssistant(router, lambda prompt: " ")
    with pytest.raises(RuntimeError):
        assistant.answer("Describe the scene.", image=MediaInput("image", "image/png", b"x"))
