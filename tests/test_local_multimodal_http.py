import json
from urllib.error import URLError

import pytest

from simba_core.multimodal.local_http import (
    LocalBackendError, LocalSpeechAdapter, LocalVisionAdapter, _LocalClient,
)
from simba_core.multimodal.router import MediaInput


def test_only_loopback_http_is_accepted():
    for url in ("https://127.0.0.1:8080", "http://example.com:8080",
                "http://192.168.1.4:8080", "http://user@localhost:8080"):
        with pytest.raises(ValueError):
            _LocalClient(url)
    assert _LocalClient("http://127.0.0.1:8080").base_url == "http://127.0.0.1:8080"


def test_vision_adapter_sends_data_uri_and_extracts_content(monkeypatch):
    adapter = LocalVisionAdapter("http://127.0.0.1:8080", "vision-model", "What is shown?")
    seen = {}

    def fake_json(path, payload):
        seen["path"], seen["payload"] = path, payload
        return {"choices": [{"message": {"content": "A red bicycle."}}]}

    monkeypatch.setattr(adapter.client, "json", fake_json)
    result = adapter.process(MediaInput("image", "image/png", b"image-bytes"))
    assert result == "A red bicycle."
    assert seen["path"] == "/v1/chat/completions"
    assert seen["payload"]["messages"][0]["content"][1]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )


def test_speech_transcription_and_tts(monkeypatch):
    adapter = LocalSpeechAdapter("http://localhost:8080", "whisper", "speech")
    seen = {}

    def fake_request(path, data, content_type):
        seen["path"], seen["data"], seen["type"] = path, data, content_type
        if path.endswith("transcriptions"):
            return json.dumps({"text": "hello SIMBA"}).encode()
        return b"RIFF-audio"

    monkeypatch.setattr(adapter.client, "request", fake_request)
    assert adapter.process(MediaInput("audio", "audio/wav", b"RIFF-data")) == "hello SIMBA"
    assert "name=\"file\"" in seen["data"].decode(errors="ignore")
    assert adapter.synthesize("Hello") == b"RIFF-audio"
    assert seen["path"] == "/v1/audio/speech"


def test_speech_requires_tts_backend_and_rejects_bad_responses(monkeypatch):
    adapter = LocalSpeechAdapter("http://127.0.0.1:8080", "whisper")
    with pytest.raises(LocalBackendError):
        adapter.synthesize("hello")
    monkeypatch.setattr(adapter.client, "request", lambda *args: b'{"text":""}')
    with pytest.raises(LocalBackendError):
        adapter.process(MediaInput("audio", "audio/wav", b"audio"))
