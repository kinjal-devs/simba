"""Resource-bounded image/audio/text routing to caller-provided local adapters."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Protocol


@dataclass(frozen=True)
class MediaInput:
    modality: str
    mime_type: str
    data: bytes | str


@dataclass(frozen=True)
class MediaResult:
    modality: str
    backend: str
    content: Any


class MediaAdapter(Protocol):
    name: str
    modality: str

    def process(self, item: MediaInput) -> Any: ...


class MultimodalRouter:
    _MIME: ClassVar[dict[str, set[str]]] = {
        "image": {"image/png", "image/jpeg", "image/webp"},
        "audio": {"audio/wav", "audio/x-wav", "audio/mpeg", "audio/ogg"},
        "text": {"text/plain", "text/markdown"},
    }

    def __init__(self, adapters: list[MediaAdapter] | None = None, max_bytes: int = 8 * 1024 * 1024) -> None:
        if not 1 <= max_bytes <= 32 * 1024 * 1024:
            raise ValueError("max_bytes must be between 1 byte and 32 MiB")
        self.max_bytes = max_bytes
        self._adapters: dict[str, MediaAdapter] = {}
        for adapter in adapters or []:
            self.register(adapter)

    def register(self, adapter: MediaAdapter) -> None:
        if adapter.modality not in self._MIME:
            raise ValueError("unsupported modality")
        if not adapter.name or adapter.modality in self._adapters:
            raise ValueError("adapter name required and modality unique")
        self._adapters[adapter.modality] = adapter

    @property
    def adapter_count(self) -> int:
        return len(self._adapters)

    def process(self, item: MediaInput) -> MediaResult:
        if item.modality not in self._MIME or item.mime_type not in self._MIME[item.modality]:
            raise ValueError("modality and MIME type do not match")
        if item.modality == "text":
            if not isinstance(item.data, str) or not item.data.strip():
                raise ValueError("text must be non-empty")
            size = len(item.data.encode("utf-8"))
        else:
            if not isinstance(item.data, bytes) or not item.data:
                raise ValueError("binary media must be non-empty bytes")
            size = len(item.data)
        if size > self.max_bytes:
            raise ValueError("media input exceeds configured size limit")
        adapter = self._adapters.get(item.modality)
        if adapter is None:
            raise RuntimeError(f"no local {item.modality} adapter is configured")
        return MediaResult(item.modality, adapter.name, adapter.process(item))
