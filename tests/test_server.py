from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from simba_core.server import create_handler, _message_prompt


class FakeModel:
    path = "/tmp/test-model.simba"

    def stream(self, prompt: str, max_tokens: int, on_text):
        for chunk in ("hello", " world"):
            if on_text(chunk) is False:
                return False
        return True


class FakeManager:
    def __init__(self):
        self.model = FakeModel()

    def acquire(self):
        return self.model


def _request(server, method: str, path: str, payload=None):
    url = f"http://127.0.0.1:{server.server_port}{path}"
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=3) as response:
            return response.status, response.headers.get("Content-Type"), response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers.get("Content-Type"), error.read()


def test_message_prompt_formats_roles_and_content() -> None:
    assert _message_prompt([
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]) == "user: hello\nassistant: hi\nassistant:"


def test_local_server_health_generate_and_openai_chat() -> None:
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), create_handler(FakeManager(), "unused", None)
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, _, body = _request(server, "GET", "/health")
        assert status == 200
        assert json.loads(body)["model_loaded"] is True

        status, _, body = _request(
            server, "POST", "/generate", {"prompt": "test", "max_new_tokens": 4}
        )
        assert status == 200
        assert json.loads(body)["text"] == "hello world"

        status, _, body = _request(server, "POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "test"}], "max_tokens": 4
        })
        assert status == 200
        result = json.loads(body)
        assert result["choices"][0]["message"]["content"] == "hello world"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_server_rejects_oversized_request_body() -> None:
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), create_handler(FakeManager(), "unused", None)
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, _, body = _request(server, "POST", "/generate", {"prompt": "x" * 100})
        assert status == 200
        assert json.loads(body)["text"] == "hello world"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
