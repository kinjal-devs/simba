"""Zero-dependency local HTTP/SSE server for the SIMBA native runtime."""

from __future__ import annotations  # noqa: I001

import argparse
import contextlib
import ctypes
import json
import os
import secrets
import select
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


STREAM_CALLBACK = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p
)


LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
PUBLIC_PATHS = ("/", "/index.html")


class SimbaError(RuntimeError):
    pass


class NativeModel:
    def __init__(self, library_path: str, model_path: str) -> None:
        self.library = ctypes.CDLL(library_path)
        self.library.simba_model_load.argtypes = [ctypes.c_char_p]
        self.library.simba_model_load.restype = ctypes.c_void_p
        self.library.simba_model_unload.argtypes = [ctypes.c_void_p]
        self.library.simba_generate_stream.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32, STREAM_CALLBACK, ctypes.c_void_p,
        ]
        self.library.simba_generate_stream.restype = ctypes.c_int
        self.library.simba_generate_stream_sampled.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_float, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_uint64, STREAM_CALLBACK, ctypes.c_void_p,
        ]
        self.library.simba_generate_stream_sampled.restype = ctypes.c_int
        self.library.simba_last_error.argtypes = []
        self.library.simba_last_error.restype = ctypes.c_char_p
        self.path = str(Path(model_path).resolve())
        self.handle = self.library.simba_model_load(os.fsencode(self.path))
        if not self.handle:
            raise SimbaError(self.error())
        self._closed = False
        self._generation_lock = threading.Lock()

    def error(self) -> str:
        value = self.library.simba_last_error()
        return value.decode("utf-8", errors="replace") if value else "unknown native error"

    def close(self) -> None:
        with self._generation_lock:
            if not self._closed and self.handle:
                self.library.simba_model_unload(self.handle)
                self.handle = None
                self._closed = True

    def stream(
        self, prompt: str, max_tokens: int, on_text: Any, sampling: dict[str, Any] | None = None
    ) -> bool:
        with self._generation_lock:
            if self._closed:
                raise SimbaError("model is closed")
            return self._stream_unlocked(prompt, max_tokens, on_text, sampling)

    def _stream_unlocked(
        self, prompt: str, max_tokens: int, on_text: Any, sampling: dict[str, Any] | None
    ) -> bool:
        def receive(pointer: int, length: int, _user_data: int) -> int:
            try:
                chunk = ctypes.string_at(pointer, length).decode("utf-8")
                return 1 if on_text(chunk) is not False else 0
            except (BrokenPipeError, ConnectionError, OSError):
                return 0

        callback = STREAM_CALLBACK(receive)
        if sampling is None:
            status = self.library.simba_generate_stream(
                self.handle, prompt.encode("utf-8"), max_tokens, callback, None
            )
        else:
            status = self.library.simba_generate_stream_sampled(
                self.handle, prompt.encode("utf-8"), max_tokens, sampling["temperature"],
                sampling["top_k"], sampling["top_p"], sampling["seed"], callback, None,
            )
        if status < 0:
            raise SimbaError(self.error())
        return status == 0


class ModelManager:
    """Holds the active model and unloads a replaced one once its last request ends."""

    def __init__(self, model: NativeModel) -> None:
        self._model = model
        self._users: dict[NativeModel, int] = {}
        self._lock = threading.RLock()

    def acquire(self) -> NativeModel:
        """Return the active model for metadata reads. Use lease() to generate."""
        with self._lock:
            return self._model

    @contextlib.contextmanager
    def lease(self):
        with self._lock:
            model = self._model
            self._users[model] = self._users.get(model, 0) + 1
        try:
            yield model
        finally:
            with self._lock:
                self._users[model] -= 1
                idle = not self._users[model]
                if idle:
                    del self._users[model]
                retired = idle and model is not self._model
            if retired:
                model.close()

    def reload(self, library_path: str, model_path: str) -> None:
        replacement = NativeModel(library_path, model_path)
        with self._lock:
            previous = self._model
            self._model = replacement
            busy = previous in self._users
        if not busy:
            previous.close()

    def close(self) -> None:
        with self._lock:
            models = {self._model, *self._users}
        for model in models:
            model.close()


def _message_prompt(messages: list[dict[str, Any]]) -> str:
    """Render chat turns in the instruction format used by InstructionDataset.

    System text is prepended to the next user turn. A single user message renders
    exactly as it does in fine-tuning.
    """
    rendered = ""
    system: list[str] = []
    for item in messages:
        if not isinstance(item, dict):
            raise TypeError("each message must be an object")
        role = str(item.get("role", "user")).strip().lower()
        content = item.get("content", "")
        if isinstance(content, list):
            content = " ".join(
                str(part.get("text", "")) for part in content if isinstance(part, dict)
            )
        content = str(content).strip()
        if role == "system":
            system.append(content)
        elif role == "user":
            instruction = "\n\n".join([*system, content])
            system = []
            separator = "\n" if rendered else ""
            rendered += f"{separator}### Instruction:\n{instruction}\n### Response:\n"
        elif role == "assistant":
            rendered += content
        else:
            raise ValueError(f"unsupported message role: {role}")
    if not rendered:
        raise ValueError("messages must include a user message")
    return rendered


def _sampling(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Validate sampling fields. Temperature 0 (the default) means greedy decoding."""
    temperature = payload.get("temperature", 0)
    top_p = payload.get("top_p", 1)
    top_k = payload.get("top_k", 0)
    seed = payload.get("seed")
    if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
        raise ValueError("temperature must be between 0 and 2")
    if type(top_p) not in (int, float) or not 0 < top_p <= 1:
        raise ValueError("top_p must be greater than 0 and at most 1")
    if type(top_k) is not int or not 0 <= top_k <= 0xFFFFFFFF:
        raise ValueError("top_k must be a non-negative integer")
    if seed is None:
        seed = secrets.randbits(63)
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be a non-negative 64-bit integer")
    if temperature == 0:
        return None
    return {"temperature": float(temperature), "top_p": float(top_p), "top_k": top_k, "seed": seed}


def _chunks(text: str, size: int = 24):
    for offset in range(0, len(text), size):
        yield text[offset : offset + size]


def create_handler(manager: ModelManager, library_path: str, admin_token: str | None, require_auth: bool = False):
    class Handler(BaseHTTPRequestHandler):
        server_version = "SIMBA/0.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[SIMBA] {self.address_string()} {fmt % args}")

        def _headers(self, status: int = 200, content_type: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()

        def _json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._headers(status)
            self.wfile.write(body)

        def _body(self) -> dict[str, Any]:
            raw_length = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_length)
            except ValueError as error:
                raise ValueError("invalid Content-Length") from error
            if length < 0 or length > 1_048_576:
                raise ValueError("request body exceeds 1 MiB limit")
            raw = self.rfile.read(length)
            value = json.loads(raw or b"{}")
            if not isinstance(value, dict):
                raise TypeError("JSON body must be an object")
            return value

        def _client_connected(self) -> bool:
            try:
                readable, _, _ = select.select([self.connection], [], [], 0)
                if readable:
                    return self.connection.recv(1, socket.MSG_PEEK) != b""
                return True
            except OSError:
                return False

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "http://127.0.0.1")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()

        def _has_token(self) -> bool:
            supplied = self.headers.get("Authorization", "").removeprefix("Bearer ")
            return admin_token is not None and secrets.compare_digest(
                supplied.encode("utf-8"), admin_token.encode("utf-8")
            )

        def _trusted_source(self) -> bool:
            """Reject cross-site pages and, on loopback, DNS-rebound host names."""
            host = self.headers.get("Host", "")
            try:
                name = urlsplit("//" + host).hostname
                origin = self.headers.get("Origin")
                if origin is not None and urlsplit(origin).netloc.lower() != host.lower():
                    return False
            except ValueError:
                return False
            return require_auth or name in LOOPBACK_HOSTS

        def _allowed(self) -> bool:
            if not self._trusted_source():
                self._json(403, {"error": "untrusted Host or Origin"})
                return False
            if require_auth and self.path not in PUBLIC_PATHS and not self._has_token():
                self._json(401, {"error": "bearer token required"})
                return False
            return True

        def do_GET(self) -> None:
            if not self._allowed():
                return
            if self.path in ("/", "/index.html"):
                page = Path(__file__).parent / "web" / "index.html"
                if not page.is_file():
                    self._json(404, {"error": "client not installed"})
                    return
                self._headers(200, "text/html; charset=utf-8")
                self.wfile.write(page.read_bytes())
                return
            if self.path == "/health":
                model = manager.acquire()
                self._json(200, {
                    "status": "ok", "model_loaded": True,
                    "model": Path(model.path).name, "version": "0.1.0",
                })
                return
            if self.path == "/v1/models":
                model = manager.acquire()
                self._json(200, {"object": "list", "data": [{
                    "id": Path(model.path).name, "object": "model", "owned_by": "local"
                }]})
                return
            self._json(404, {"error": "not found"})

        def _respond(
            self, model: NativeModel, prompt: str, max_tokens: int, stream: bool,
            sampling: dict[str, Any] | None,
        ) -> None:
            if self.path == "/generate" and not stream:
                pieces: list[str] = []
                model.stream(prompt, max_tokens, lambda chunk: pieces.append(chunk) or True, sampling)
                self._json(200, {"text": "".join(pieces), "model": Path(model.path).name})
                return

            request_id = "chatcmpl-" + uuid.uuid4().hex
            created = int(time.time())
            is_chat = self.path == "/v1/chat/completions"
            if stream:
                self._headers(200, "text/event-stream; charset=utf-8")
                self.wfile.write(b": SIMBA stream\n\n")
                self.wfile.flush()

                def emit(chunk: str) -> bool:
                    if not self._client_connected():
                        return False
                    choice_delta = {"content": chunk} if is_chat else {}
                    choice = {"index": 0, "delta": choice_delta} if is_chat else {
                        "index": 0, "text": chunk, "finish_reason": None
                    }
                    event = {
                        "id": request_id, "object": "chat.completion.chunk" if is_chat
                        else "text_completion", "created": created,
                        "model": Path(model.path).name, "choices": [choice],
                    }
                    self.wfile.write(("data: " + json.dumps(event, ensure_ascii=False) + "\n\n").encode("utf-8"))
                    self.wfile.flush()
                    return True

                completed = model.stream(prompt, max_tokens, emit, sampling)
                if completed:
                    final_choice = {"index": 0, "delta": {}, "finish_reason": "stop"} if is_chat else {"index": 0, "text": "", "finish_reason": "stop"}
                    final_event = {"id": request_id, "object": "chat.completion.chunk" if is_chat else "text_completion", "created": created, "model": Path(model.path).name, "choices": [final_choice]}
                    self.wfile.write(("data: " + json.dumps(final_event) + "\n\n").encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                return

            pieces = []
            model.stream(prompt, max_tokens, lambda chunk: pieces.append(chunk) or True, sampling)
            text = "".join(pieces)
            if self.path == "/generate":
                self._json(200, {"text": text, "model": Path(model.path).name})
                return
            if is_chat:
                response = {
                    "id": request_id, "object": "chat.completion", "created": created,
                    "model": Path(model.path).name,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                 "finish_reason": "stop"}],
                }
            else:
                response = {
                    "id": request_id, "object": "text_completion", "created": created,
                    "model": Path(model.path).name,
                    "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
                }
            self._json(200, response)

        def do_POST(self) -> None:
            if not self._allowed():
                return
            try:
                payload = self._body()
                if self.path == "/admin/reload":
                    if not self._has_token():
                        self._json(403, {"error": "admin token required"})
                        return
                    model_path = payload.get("model")
                    if not isinstance(model_path, str) or not model_path:
                        raise ValueError("model is required")
                    manager.reload(library_path, model_path)
                    self._json(200, {"status": "reloaded", "model": Path(model_path).name})
                    return
                if self.path not in ("/generate", "/v1/completions", "/v1/chat/completions"):
                    self._json(404, {"error": "not found"})
                    return

                if self.path == "/v1/chat/completions":
                    messages = payload.get("messages", [])
                    if not isinstance(messages, list):
                        raise TypeError("messages must be a list")
                    prompt = _message_prompt(messages)
                else:
                    prompt = payload.get("prompt", "")
                if not isinstance(prompt, str) or "\x00" in prompt:
                    raise ValueError("prompt must be a string without NUL bytes")
                max_tokens = int(payload.get("max_new_tokens", payload.get("max_tokens", 64)))
                if max_tokens < 0 or max_tokens > 1024:
                    raise ValueError("max_tokens must be between 0 and 1024")
                stream = bool(payload.get("stream", False))
                sampling = _sampling(payload)
                with manager.lease() as model:
                    self._respond(model, prompt, max_tokens, stream, sampling)
            except (ValueError, TypeError, OverflowError, json.JSONDecodeError) as error:
                self._json(400, {"error": str(error)})
            except (BrokenPipeError, ConnectionError):
                return
            except SimbaError as error:
                self._json(500, {"error": str(error)})
            except Exception as error:  # noqa: BLE001 - keep the server alive after request failures
                self._json(500, {"error": f"internal server error: {error}"})

    return Handler


class _IPv6Server(ThreadingHTTPServer):
    address_family = socket.AF_INET6


def _server_class(host: str) -> type[ThreadingHTTPServer]:
    return _IPv6Server if ":" in host else ThreadingHTTPServer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local SIMBA HTTP API.")
    parser.add_argument("--model", required=True, help="Path to a .simba model")
    parser.add_argument("--library", default=os.environ.get("SIMBA_LIBRARY"),
                        help="Path to libsimba.so / simba.dll")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--admin-token", default=os.environ.get("SIMBA_ADMIN_TOKEN"))
    args = parser.parse_args()
    if not args.library:
        parser.error("--library or SIMBA_LIBRARY is required")
    if args.host not in LOOPBACK_HOSTS and not args.admin_token:
        parser.error("remote binding requires --admin-token")
    model = NativeModel(args.library, args.model)
    manager = ModelManager(model)
    remote = args.host not in LOOPBACK_HOSTS
    server = _server_class(args.host)((args.host, args.port), create_handler(
        manager, args.library, args.admin_token, require_auth=remote
    ))
    shown = f"[{args.host}]" if ":" in args.host else args.host
    print(f"SIMBA API ready: http://{shown}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping SIMBA API...")
    finally:
        server.server_close()
        manager.close()


if __name__ == "__main__":
    main()
