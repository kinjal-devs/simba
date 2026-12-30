"""Provider protocol shared by native and HTTP model backends."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from simba_core.providers.openai_compatible import ChatResponse


class ModelProvider(Protocol):
    """Minimal chat interface implemented by interchangeable model backends."""

    name: str

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> ChatResponse: ...
