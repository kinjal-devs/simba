"""Dependency-free OpenAI-compatible chat transport for SIMBA model backends."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class ProviderError(RuntimeError):
    """A configured model provider could not complete a request."""


@dataclass(frozen=True)
class ChatResponse:
    content: str
    model: str
    usage: dict[str, Any] | None = None


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ProviderError("provider redirects are not allowed")


class OpenAICompatibleProvider:
    """Chat-completions adapter for llama.cpp and compatible HTTP servers.

    The endpoint is explicitly configured by the caller. No provider is contacted
    automatically and no model is downloaded by this class.
    """

    name = "openai-compatible"

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout: float = 60.0,
        max_response_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        parsed = urlsplit(base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("base_url must be an HTTP(S) URL without credentials, query, or fragment")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be non-empty")
        if not 0.1 <= timeout <= 300:
            raise ValueError("timeout must be between 0.1 and 300 seconds")
        if not 1024 <= max_response_bytes <= 16 * 1024 * 1024:
            raise ValueError("max_response_bytes must be between 1 KiB and 16 MiB")
        if api_key is not None and (not isinstance(api_key, str) or not api_key.strip()):
            raise ValueError("api_key must be non-empty when supplied")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_response_bytes = max_response_bytes
        self._opener = build_opener(_NoRedirect())

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> ChatResponse:
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        normalized: list[dict[str, str]] = []
        for item in messages:
            if not isinstance(item, dict):
                raise TypeError("each message must be an object")
            role, content = item.get("role"), item.get("content")
            if role not in {"system", "user", "assistant", "tool"}:
                raise ValueError("unsupported message role")
            if not isinstance(content, str):
                raise TypeError("message content must be text")
            normalized.append({"role": role, "content": content})
        if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")
        if type(max_tokens) is not int or not 1 <= max_tokens <= 8192:
            raise ValueError("max_tokens must be between 1 and 8192")
        selected_model = model or self.model
        if not isinstance(selected_model, str) or not selected_model.strip():
            raise ValueError("model must be non-empty")
        payload = json.dumps(
            {
                "model": selected_model,
                "messages": normalized,
                "temperature": float(temperature),
                "max_tokens": max_tokens,
                "stream": False,
            },
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key is not None:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(
            self.base_url + "/v1/chat/completions",
            data=payload,
            headers=headers,
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                raw = response.read(self.max_response_bytes + 1)
        except HTTPError as exc:
            raise ProviderError(f"provider returned HTTP {exc.code}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise ProviderError("provider request failed") from exc
        if len(raw) > self.max_response_bytes:
            raise ProviderError("provider response exceeds configured limit")
        try:
            result = json.loads(raw)
            choice = result["choices"][0]
            content = choice["message"]["content"]
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError("provider returned an invalid chat-completions response") from exc
        if not isinstance(result, dict) or not isinstance(content, str) or not content.strip():
            raise ProviderError("provider returned empty assistant content")
        usage = result.get("usage")
        return ChatResponse(
            content=content,
            model=str(result.get("model") or selected_model),
            usage=usage if isinstance(usage, dict) else None,
        )
