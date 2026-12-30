"""Composition root for SIMBA's local platform services."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from simba_core.agents.runner import AgentRunner
from simba_core.agents.tools import ToolRegistry, default_registry
from simba_core.knowledge.store import KnowledgeStore
from simba_core.multimodal.router import MediaAdapter, MultimodalRouter
from simba_core.platform.diagnostics import diagnose
from simba_core.platform.memory import MemoryStore
from simba_core.platform.models import ModelRegistry
from simba_core.providers.router import ProviderRouter


class PlatformRuntime:
    """Wire local memory, retrieval, tools, media routing and model inventory."""

    def __init__(self, data_dir: str | Path, namespace: str = "default") -> None:
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.namespace = namespace
        self.memory = MemoryStore(self.data_dir / "memory.sqlite3", namespace)
        self.knowledge = KnowledgeStore(self.data_dir / "knowledge.sqlite3", namespace)
        self.models = ModelRegistry(self.data_dir / "models")
        self.tools: ToolRegistry = default_registry()
        self.multimodal = MultimodalRouter()
        self.providers = ProviderRouter()

    def create_agent(
        self,
        model: Callable[[list[dict[str, Any]]], dict[str, Any]],
        *,
        max_steps: int = 4,
    ) -> AgentRunner:
        """Create a bounded agent using only this runtime's registered tools."""
        return AgentRunner(model, self.tools, max_steps=max_steps)

    def register_provider(self, provider: Any) -> None:
        self.providers.register(provider)

    def register_media_adapter(self, adapter: MediaAdapter) -> None:
        """Register an explicitly supplied local adapter; no model is downloaded."""
        self.multimodal.register(adapter)

    def health(self, native_library: str | Path | None = None) -> dict[str, Any]:
        report = diagnose(self.data_dir, self.models, native_library)
        database_checks = report["sqlite_databases"]
        report["components"] = {
            "memory": "ready" if database_checks["memory"]["ok"] else "degraded",
            "knowledge": "ready" if database_checks["knowledge"]["ok"] else "degraded",
            "tools": len(self.tools.describe()),
            "multimodal_adapters": self.multimodal.adapter_count,
        }
        return report
