from __future__ import annotations

import contextlib
import json
import socket
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from simba_core.server import _message_prompt, create_handler


class FakeModel:
    path = "/tmp/test-model.simba"

    def stream(self, prompt: str, max_tokens: int, on_text, sampling=None):
        for chunk in ("hello", " world"):
            if on_text(chunk) is False:
                return False
        return True


class FakeManager:
    def __init__(self):
        self.model = FakeModel()

    def acquire(self):
        return self.model

    @contextlib.contextmanager
    def lease(self):
        yield self.model


def _request(server, method: str, path: str, payload=None, headers=None):
    url = f"http://127.0.0.1:{server.server_port}{path}"
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=3) as response:
            return response.status, response.headers.get("Content-Type"), response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers.get("Content-Type"), error.read()


def test_message_prompt_formats_roles_and_content() -> None:
    assert _message_prompt([
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]) == "### Instruction:\nhello\n### Response:\nhi"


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

        status, _, body = _request(server, "GET", "/v1/models")
        assert status == 200
        assert json.loads(body)["data"][0]["object"] == "model"

        status, content_type, body = _request(server, "GET", "/")
        assert status == 200
        assert content_type.startswith("text/html")
        assert b"SIMBA Local" in body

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

        status, _, body = _request(server, "POST", "/v1/completions", {
            "prompt": "test", "max_tokens": 4
        })
        assert status == 200
        assert json.loads(body)["choices"][0]["text"] == "hello world"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_server_streams_openai_chat_events() -> None:
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), create_handler(FakeManager(), "unused", None)
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, content_type, body = _request(server, "POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "test"}],
            "max_tokens": 4, "stream": True,
        })
        text = body.decode("utf-8")
        assert status == 200
        assert content_type.startswith("text/event-stream")
        assert '"content": "hello"' in text
        assert '"content": " world"' in text
        assert "data: [DONE]" in text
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
        with socket.create_connection(("127.0.0.1", server.server_port), timeout=3) as client:
            request = (
                "POST /generate HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{server.server_port}\r\n"
                "Content-Type: application/json\r\n"
                "Content-Length: 1048577\r\n"
                "Connection: close\r\n\r\n"
            )
            client.sendall(request.encode("ascii"))
            chunks = []
            while True:
                part = client.recv(4096)
                if not part:
                    break
                chunks.append(part)
            response = b"".join(chunks).decode("utf-8", errors="replace")
        assert "400" in response.splitlines()[0]
        assert "1 MiB" in response
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)

def test_remote_server_requires_bearer_token() -> None:
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), create_handler(FakeManager(), "unused", "secret", require_auth=True)
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, _, _ = _request(server, "GET", "/health")
        assert status == 401
        status, _, body = _request(
            server, "GET", "/health", headers={"Authorization": "Bearer secret"}
        )
        assert status == 200
        assert json.loads(body)["status"] == "ok"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
