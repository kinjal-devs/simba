# M5 — Transport and client bridge

M5 connects the standalone C++17 inference engine to local applications. The implementation
uses the Python standard library for HTTP serving and a small C ABI for native interop; it
does not call a paid API or require a cloud account.

## Components

- **HTTP API:** simba-serve exposes GET /health, GET /v1/models, POST /generate,
  POST /v1/completions, and POST /v1/chat/completions.
- **Streaming and cancellation:** OpenAI-style endpoints accept "stream": true and emit
  Server-Sent Events. Text is emitted from the C++ generation loop in UTF-8-safe chunks.
  Closing/aborting the HTTP response stops generation through the C ABI callback.
- **Runtime lifecycle:** the server loads a model at startup and provides a token-protected
  POST /admin/reload endpoint. Old model handles are retained until shutdown so requests
  already using them cannot access freed native memory.
- **C ABI:** libsimba exports load/unload, one-shot generation, streaming generation,
  cancellation-by-callback, error retrieval, and string cleanup.
- **Browser client:** GET / serves a local chat page. It uses the local API only.
- **Android bridge:** an optional NDK/JNI target and Java wrapper are provided under
  android/. The host app owns its UI and lifecycle.
- **Offline mode:** after the source, native library, model artifact and Python runtime are
  installed, serving and inference run locally without an internet connection.

## Build

~~~sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
python -m pip install -e .
~~~

The shared library is named libsimba.so on Linux/Termux, libsimba.dylib on macOS, and
simba.dll on Windows.

## Run locally

~~~sh
python -m simba_core.server --model ./artifacts/model.simba --library ./build/libsimba.so
~~~

Then open http://127.0.0.1:8787 in a browser. The server binds to loopback by default.

## HTTP examples

Health:

~~~sh
curl http://127.0.0.1:8787/health
~~~

Plain generation (returns generated continuation only):

~~~sh
curl -X POST http://127.0.0.1:8787/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Hello","max_new_tokens":48}'
~~~

OpenAI-compatible chat:

~~~sh
curl -X POST http://127.0.0.1:8787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":48}'
~~~

Streaming:

~~~sh
curl -N -X POST http://127.0.0.1:8787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":48,"stream":true}'
~~~

Stop a streamed request by closing the client connection (for example, Ctrl+C in curl).
The server returns from the native generation loop when its stream callback can no longer
write to the disconnected client.

## Model reload

Set an admin token at server startup:

~~~sh
SIMBA_ADMIN_TOKEN='choose-a-local-secret' python -m simba_core.server \
  --model ./artifacts/model.simba --library ./build/libsimba.so
~~~

Then reload a model:

~~~sh
curl -X POST http://127.0.0.1:8787/admin/reload \
  -H 'Authorization: Bearer choose-a-local-secret' \
  -H 'Content-Type: application/json' \
  -d '{"model":"./artifacts/another-model.simba"}'
~~~

When binding to a non-loopback interface, an admin token is mandatory and all API routes
require that bearer token. Do not expose the server directly to the public internet: TLS,
rate limiting, multi-user authentication, and production process supervision are not included.

## C ABI

Header: engine/include/simba/c_api.h.

- simba_model_load(path) returns an opaque handle.
- simba_generate(handle, prompt, limit, output_length) returns a malloc-owned byte string and
  writes its byte length; release it with simba_free_string.
- simba_generate_stream(handle, prompt, limit, callback, user_data) sends generated text
  chunks to the callback. Return non-zero to continue or zero to cancel.
- simba_model_unload(handle) releases the model.
- simba_last_error() returns the calling thread's last error.

Do not unload a handle while another thread is using it. The Python server keeps model handles
alive across reloads to protect in-flight requests.

## Scope limits

- Greedy decoding only; sampling controls and tool calling are not implemented.
- The server is a single-process local development API, not a hardened public service.
- The Android JNI target requires the Android NDK and has not been built by Termux CI.
- The Android wrapper currently provides one-shot generation; Android streaming UI is left to
  a future host-app integration.


## Offline bundle

Create a portable archive containing the .simba model, native shared library, minimal Python
server package, browser client and launch scripts:

~~~sh
python -m simba_core.bundle --model ./artifacts/model.simba \\
  --library ./build/libsimba.so --output ./artifacts/simba-offline.zip
~~~

Transfer and extract the archive on a compatible device with Python 3.10+ and the matching
native-library ABI. On Linux, Termux or macOS, run chmod +x run.sh and ./run.sh. On Windows,
run run.bat. The archive does not include Python itself or Android NDK runtime components.

## Chat format, sampling and access rules

- `/v1/chat/completions` renders turns in the fine-tuning format (`### Instruction:` / `### Response:`). `/generate` and `/v1/completions` pass the prompt through unchanged.
- `temperature` (default 0, greedy), `top_k`, `top_p` and `seed` control sampling.
- Requests with a foreign `Origin` are refused. On loopback, the `Host` must also be a loopback name.
- When bound beyond loopback, the browser page loads without a token; API calls still require it.
