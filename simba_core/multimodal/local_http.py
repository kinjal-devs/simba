"""Loopback-only OpenAI-compatible adapters for locally hosted vision and speech models.

No model is downloaded and media is never sent to a non-loopback host. A compatible
local server (for example, a vision-capable llama.cpp server and a Whisper/TTS
server exposing the documented OpenAI-compatible routes) must be started separately.
"""
from __future__ import annotations

import base64
import ipaddress
import json
import mimetypes
import socket
import uuid
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, HTTPRedirectHandler
from typing import Any
from urllib.parse import urlsplit

from simba_core.multimodal.router import MediaInput


class LocalBackendError(RuntimeError):
    """A local model backend could not complete the requested operation."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise LocalBackendError("local model backend redirects are not allowed")


def _validate_loopback_url(base_url: str) -> str:
    parsed = urlsplit(base_url)
    if parsed.scheme != "http" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("local backend URL must be an http URL without credentials")
    if parsed.port not in (None, 80, 8080, 8000, 8081, 5000, 5001, 7860, 7861):
        raise ValueError("local backend port is not in the allowed local-port set")
    host = parsed.hostname.lower()
    if host != "localhost":
        try:
            if not ipaddress.ip_address(host).is_loopback:
                raise ValueError("backend must bind to loopback only")
        except ValueError as exc:
            raise ValueError("backend must use localhost, 127.0.0.1, or ::1") from exc
    if parsed.query or parsed.fragment:
        raise ValueError("backend base URL must not contain query or fragment")
    return base_url.rstrip("/")


@dataclass
class _LocalClient:
    base_url: str
    timeout: float = 60.0
    max_response_bytes: int = 8 * 1024 * 1024

    def __post_init__(self) -> None:
        self.base_url = _validate_loopback_url(self.base_url)
        if not 0.1 <= self.timeout <= 300:
            raise ValueError("timeout must be between 0.1 and 300 seconds")
        if not 1024 <= self.max_response_bytes <= 32 * 1024 * 1024:
            raise ValueError("max_response_bytes must be between 1 KiB and 32 MiB")
        self._opener = build_opener(_NoRedirect())

    def request(self, path: str, data: bytes, content_type: str) -> bytes:
        if not path.startswith("/") or "://" in path:
            raise ValueError("backend path must be an absolute relative path")
        req = Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": content_type, "Accept": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=self.timeout) as response:
                body = response.read(self.max_response_bytes + 1)
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            raise LocalBackendError(f"local backend request failed: {exc}") from exc
        if len(body) > self.max_response_bytes:
            raise LocalBackendError("local backend response exceeds configured limit")
        return body

    def json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        raw = self.request(path, json.dumps(payload).encode("utf-8"), "application/json")
        try:
            result = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LocalBackendError("local backend returned invalid JSON") from exc
        if not isinstance(result, dict):
            raise LocalBackendError("local backend response must be a JSON object")
        return result


class LocalVisionAdapter:
    """Image question answering through a local OpenAI-compatible vision endpoint."""

    name = "local-openai-vision"
    modality = "image"

    def __init__(self, base_url: str, model: str, prompt: str = "Describe this image.",
                 timeout: float = 90.0) -> None:
        if not model.strip() or not prompt.strip():
            raise ValueError("model and prompt must be non-empty")
        self.client = _LocalClient(base_url, timeout)
        self.model = model
        self.prompt = prompt

    def process(self, item: MediaInput) -> str:
        if item.modality != "image" or not isinstance(item.data, bytes):
            raise ValueError("LocalVisionAdapter requires binary image input")
        encoded = base64.b64encode(item.data).decode("ascii")
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": self.prompt},
                {"type": "image_url", "image_url": {
                    "url": f"data:{item.mime_type};base64,{encoded}"
                }},
            ]}],
            "temperature": 0,
        }
        result = self.client.json("/v1/chat/completions", payload)
        try:
            content = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LocalBackendError("vision backend response has no assistant content") from exc
        if not isinstance(content, str) or not content.strip():
            raise LocalBackendError("vision backend returned empty content")
        return content.strip()


class LocalSpeechAdapter:
    """Local speech-to-text plus optional text-to-speech using OpenAI-compatible routes."""

    name = "local-openai-speech"
    modality = "audio"

    def __init__(self, base_url: str, stt_model: str, tts_model: str | None = None,
                 voice: str = "alloy", timeout: float = 120.0) -> None:
        if not stt_model.strip() or (tts_model is not None and not tts_model.strip()):
            raise ValueError("speech model names must be non-empty")
        self.client = _LocalClient(base_url, timeout, 16 * 1024 * 1024)
        self.stt_model = stt_model
        self.tts_model = tts_model
        self.voice = voice

    def process(self, item: MediaInput) -> str:
        if item.modality != "audio" or not isinstance(item.data, bytes):
            raise ValueError("LocalSpeechAdapter requires binary audio input")
        boundary = "simba-" + uuid.uuid4().hex
        filename = "audio" + (mimetypes.guess_extension(item.mime_type) or ".bin")
        parts = [
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{self.stt_model}\r\n".encode(),
            (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
             f"filename=\"{filename}\"\r\nContent-Type: {item.mime_type}\r\n\r\n").encode(),
            item.data,
            f"\r\n--{boundary}--\r\n".encode(),
        ]
        raw = self.client.request("/v1/audio/transcriptions", b"".join(parts),
                                  f"multipart/form-data; boundary={boundary}")
        try:
            result = json.loads(raw)
            text = result["text"]
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise LocalBackendError("speech backend returned an invalid transcription") from exc
        if not isinstance(text, str) or not text.strip():
            raise LocalBackendError("speech backend returned an empty transcription")
        return text.strip()

    def synthesize(self, text: str, response_format: str = "wav") -> bytes:
        """Generate speech bytes. TTS is optional and requires a configured tts_model."""
        if self.tts_model is None:
            raise LocalBackendError("text-to-speech model is not configured")
        if not text.strip() or len(text) > 12000:
            raise ValueError("speech text must contain 1 to 12000 characters")
        if response_format not in {"wav", "mp3", "opus", "aac", "flac"}:
            raise ValueError("unsupported speech response format")
        payload = {"model": self.tts_model, "input": text, "voice": self.voice,
                   "response_format": response_format}
        raw = self.client.request("/v1/audio/speech", json.dumps(payload).encode(),
                                  "application/json")
        if not raw:
            raise LocalBackendError("speech backend returned empty audio")
        return raw
