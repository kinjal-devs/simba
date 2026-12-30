"""Bounded cross-modal orchestration over local media adapters and a text model."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable

from simba_core.multimodal.router import MediaInput, MultimodalRouter


@dataclass(frozen=True)
class CrossModalResult:
    answer: str
    image_context: str | None
    audio_transcript: str | None
    modalities: tuple[str, ...]


class CrossModalAssistant:
    """Combine local image/audio adapter outputs with a caller-provided text model.

    The text model callback receives a single bounded prompt and must itself be
    configured for local inference if the caller requires offline operation.
    """

    def __init__(
        self,
        router: MultimodalRouter,
        generate_text: Callable[[str], str],
        max_context_chars: int = 12000,
    ) -> None:
        if not 256 <= max_context_chars <= 64000:
            raise ValueError("max_context_chars must be between 256 and 64000")
        self.router = router
        self.generate_text = generate_text
        self.max_context_chars = max_context_chars

    def answer(
        self,
        question: str,
        image: MediaInput | None = None,
        audio: MediaInput | None = None,
    ) -> CrossModalResult:
        if not question.strip():
            raise ValueError("question must be non-empty")
        if image is None and audio is None:
            raise ValueError("at least one image or audio input is required")
        if image is not None and image.modality != "image":
            raise ValueError("image argument must contain image modality")
        if audio is not None and audio.modality != "audio":
            raise ValueError("audio argument must contain audio modality")

        image_context = None
        audio_transcript = None
        if image is not None:
            image_context = str(self.router.process(image).content).strip()
            if not image_context:
                raise RuntimeError("image adapter returned empty context")
        if audio is not None:
            audio_transcript = str(self.router.process(audio).content).strip()
            if not audio_transcript:
                raise RuntimeError("audio adapter returned empty transcript")

        sections = [
            "Answer the user's question using only the supplied media observations.",
            "If an observation is insufficient, say what cannot be determined.",
            f"Question: {question.strip()}",
        ]
        if image_context is not None:
            sections.append(f"Image observation: {image_context}")
        if audio_transcript is not None:
            sections.append(f"Audio transcript: {audio_transcript}")
        prompt = "\n\n".join(sections)
        if len(prompt) > self.max_context_chars:
            raise ValueError("combined media context exceeds configured character limit")
        answer = self.generate_text(prompt)
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("text model returned an empty answer")
        modalities = tuple(
            modality for modality, present in (("image", image is not None),
                                                ("audio", audio is not None)) if present
        )
        return CrossModalResult(answer.strip(), image_context, audio_transcript, modalities)
