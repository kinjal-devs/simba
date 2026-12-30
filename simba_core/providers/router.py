"""Explicit provider selection without hidden network fallback."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from simba_core.providers.openai_compatible import ChatResponse
from simba_core.providers.protocol import ModelProvider


class ProviderRouter:
    """Registry of model providers; requests go only to the selected provider."""

    def __init__(self) -> None:
        self._providers: dict[str, ModelProvider] = {}

    def register(self, provider: ModelProvider) -> None:
        if not isinstance(provider.name, str) or not provider.name.strip():
            raise ValueError("provider name must be non-empty")
        if provider.name in self._providers:
            raise ValueError(f"provider already registered: {provider.name}")
        self._providers[provider.name] = provider

    def names(self) -> list[str]:
        return sorted(self._providers)

    def chat(
        self,
        provider_name: str,
        messages: Sequence[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> ChatResponse:
        provider = self._providers.get(provider_name)
        if provider is None:
            raise KeyError(f"unknown provider: {provider_name}")
        return provider.chat(
            list(messages),
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
