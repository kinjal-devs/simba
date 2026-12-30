from __future__ import annotations

import json

import pytest

from simba_core.providers import OpenAICompatibleProvider, ProviderError, ProviderRouter


class _Response:
    def __init__(self, payload: dict):
        self.payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self, _limit):
        return self.payload


class _Opener:
    def __init__(self, response):
        self.response = response
        self.request = None

    def open(self, request, timeout):
        self.request = request
        assert timeout == 2
        return self.response


def _provider(payload):
    provider = OpenAICompatibleProvider(
        "http://127.0.0.1:8080", "qwen-local", api_key="test-key", timeout=2
    )
    provider._opener = _Opener(_Response(payload))
    return provider


def test_openai_compatible_provider_parses_chat_response():
    provider = _provider({
        "model": "qwen-local",
        "choices": [{"message": {"role": "assistant", "content": "SIMBA is ready."}}],
        "usage": {"total_tokens": 8},
    })
    result = provider.chat([{"role": "user", "content": "Status?"}], max_tokens=32)
    assert result.content == "SIMBA is ready."
    assert result.model == "qwen-local"
    assert result.usage == {"total_tokens": 8}
    assert provider._opener.request.full_url.endswith("/v1/chat/completions")
    assert provider._opener.request.get_header("Authorization") == "Bearer test-key"


def test_provider_rejects_invalid_url_and_arguments():
    with pytest.raises(ValueError):
        OpenAICompatibleProvider("file:///tmp/model", "model")
    provider = _provider({"choices": [{"message": {"content": "ok"}}]})
    with pytest.raises(ValueError):
        provider.chat([], max_tokens=4)
    with pytest.raises(ValueError):
        provider.chat([{"role": "user", "content": "x"}], temperature=3)


def test_provider_rejects_malformed_and_empty_responses():
    malformed = _provider({"choices": []})
    with pytest.raises(ProviderError):
        malformed.chat([{"role": "user", "content": "hello"}])
    empty = _provider({"choices": [{"message": {"content": " "}}]})
    with pytest.raises(ProviderError):
        empty.chat([{"role": "user", "content": "hello"}])


def test_router_uses_only_explicitly_selected_provider():
    provider = _provider({"choices": [{"message": {"content": "hello"}}]})
    router = ProviderRouter()
    router.register(provider)
    assert router.names() == ["openai-compatible"]
    assert router.chat("openai-compatible", [{"role": "user", "content": "hi"}]).content == "hello"
    with pytest.raises(KeyError):
        router.chat("missing", [{"role": "user", "content": "hi"}])


def test_router_rejects_duplicate_provider_names():
    router = ProviderRouter()
    router.register(_provider({"choices": [{"message": {"content": "hello"}}]}))
    with pytest.raises(ValueError):
        router.register(_provider({"choices": [{"message": {"content": "hello"}}]}))
