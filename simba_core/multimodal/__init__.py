"""Typed multimodal routing with explicit local backend adapters."""

from simba_core.multimodal.local_http import (
    LocalBackendError,
    LocalSpeechAdapter,
    LocalVisionAdapter,
)
from simba_core.multimodal.pipeline import CrossModalAssistant, CrossModalResult
from simba_core.multimodal.router import MediaInput, MediaResult, MultimodalRouter

__all__ = [
    "CrossModalAssistant",
    "CrossModalResult",
    "LocalBackendError",
    "LocalSpeechAdapter",
    "LocalVisionAdapter",
    "MediaInput",
    "MediaResult",
    "MultimodalRouter",
]
