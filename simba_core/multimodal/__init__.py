"""Typed multimodal routing with explicit local backend adapters."""

from simba_core.multimodal.router import MediaInput, MediaResult, MultimodalRouter
from simba_core.multimodal.local_http import LocalBackendError, LocalSpeechAdapter, LocalVisionAdapter

__all__ = ["MediaInput", "MediaResult", "MultimodalRouter", "LocalBackendError", "LocalSpeechAdapter", "LocalVisionAdapter"]
