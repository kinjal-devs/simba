import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from simba_core.multimodal.local_http import _LocalClient
from simba_core.server import ModelManager, _message_prompt, _sampling, create_handler


class FakeModel:
    path = "fake.simba"

    def __init__(self):
        self.closed = False
        self.calls = []

    def stream(self, prompt, max_tokens, on_text, sampling=None):
        self.calls.append((prompt, sampling))
        on_text("ok")
        return True

    def close(self):
        self.closed = True


def serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def request(server, method, path, body=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    connection.request(method, path, body, headers or {})
    response = connection.getresponse()
    result = response.status, response.read()
    connection.close()
    return result


@pytest.fixture
def run():
    servers = []

    def start(require_auth=False):
        model = FakeModel()
        handler = create_handler(ModelManager(model), "unused", "secret", require_auth)
        servers.append(serve(handler))
        return servers[-1], model

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def test_single_turn_matches_training_format():
    rendered = _message_prompt([{"role": "user", "content": " Hi "}])
    assert rendered == "### Instruction:\nHi\n### Response:\n"


def test_history_and_system_text_are_rendered():
    rendered = _message_prompt([
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "A"},
        {"role": "assistant", "content": "B"},
        {"role": "user", "content": "C"},
    ])
    assert rendered == (
        "### Instruction:\nBe brief.\n\nA\n### Response:\nB\n"
        "### Instruction:\nC\n### Response:\n"
    )


@pytest.mark.parametrize("payload", [
    {"temperature": 3}, {"temperature": "1"}, {"top_p": 0}, {"top_k": -1}, {"seed": -1},
])
def test_invalid_sampling_is_rejected(payload):
    with pytest.raises(ValueError):
        _sampling(payload)


def test_sampling_reaches_model(run):
    server, model = run()
    body = json.dumps({"prompt": "x", "temperature": 0.5, "seed": 7})
    assert request(server, "POST", "/generate", body)[0] == 200
    assert model.calls[0][1] == {"temperature": 0.5, "top_p": 1.0, "top_k": 0, "seed": 7}


@pytest.mark.parametrize("headers", [
    {"Origin": "https://evil.example"}, {"Host": "evil.example"},
])
def test_untrusted_source_is_rejected(run, headers):
    server, model = run()
    assert request(server, "POST", "/generate", '{"prompt":"x"}', headers)[0] == 403
    assert not model.calls


def test_remote_mode_serves_page_but_protects_api(run):
    server, _ = run(require_auth=True)
    assert request(server, "GET", "/")[0] == 200
    assert request(server, "GET", "/health")[0] == 401
    assert request(server, "GET", "/health", headers={"Authorization": "Bearer \xe9"})[0] == 401
    good = {"Authorization": "Bearer secret"}
    assert request(server, "GET", "/health", headers=good)[0] == 200


def test_infinite_token_limit_is_a_client_error(run):
    server, _ = run()
    assert request(server, "POST", "/generate", '{"prompt":"x","max_tokens":1e999}')[0] == 400


def test_reload_closes_old_model_after_its_last_request(monkeypatch):
    old, new = FakeModel(), FakeModel()
    manager = ModelManager(old)
    monkeypatch.setattr("simba_core.server.NativeModel", lambda *_: new)
    with manager.lease() as leased:
        manager.reload("lib", "model")
        assert leased is old and not old.closed
    assert old.closed and not new.closed


def test_local_adapter_ignores_proxy_settings(monkeypatch):
    seen = []

    class Proxy(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(self.path)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    proxy = serve(Proxy)
    monkeypatch.setenv("http_proxy", f"http://127.0.0.1:{proxy.server_port}")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    try:
        with pytest.raises(Exception, match="local backend request failed"):
            _LocalClient("http://127.0.0.1:1", timeout=2).request("/v1/x", b"media", "text/plain")
        assert not seen
    finally:
        proxy.shutdown()
        proxy.server_close()
