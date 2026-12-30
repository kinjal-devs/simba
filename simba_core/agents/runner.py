"""Bounded model/tool loop; model output can invoke only registered tools."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from simba_core.agents.tools import ToolRegistry


class AgentRunner:
    def __init__(self, model: Callable[[list[dict[str, Any]]], dict[str, Any]], tools: ToolRegistry, max_steps: int = 4) -> None:
        if not 1 <= max_steps <= 8:
            raise ValueError("max_steps must be between 1 and 8")
        self.model, self.tools, self.max_steps = model, tools, max_steps

    def run(self, prompt: str) -> dict[str, Any]:
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 16000:
            raise ValueError("prompt must contain 1..16000 characters")
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        trace: list[dict[str, Any]] = []
        for _ in range(self.max_steps):
            response = self.model(messages)
            if not isinstance(response, dict):
                raise TypeError("model response must be an object")
            call = response.get("tool_call")
            if call is None:
                content = response.get("content", "")
                if not isinstance(content, str):
                    raise TypeError("model content must be text")
                return {"status": "complete", "content": content, "trace": trace}
            if not isinstance(call, dict) or set(call) - {"name", "arguments"}:
                raise ValueError("malformed tool call")
            name, arguments = call.get("name"), call.get("arguments", {})
            if not isinstance(name, str) or not isinstance(arguments, dict):
                raise TypeError("invalid tool call types")
            result = self.tools.invoke(name, arguments)
            trace.append(result)
            messages.extend([{"role": "assistant", "tool_call": call}, {"role": "tool", "name": name, "content": result}])
        return {"status": "step_limit", "content": "", "trace": trace}
