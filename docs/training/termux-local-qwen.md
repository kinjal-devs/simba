# SIMBA local Qwen inference on Termux

This path runs llama.cpp and Qwen3 locally on the Android device. SIMBA talks
to the loopback-only llama.cpp server through its existing Python provider
adapter. No external inference API, API key, account token, tunnel, or paid
service is used.

The first setup needs internet access to obtain build tools, llama.cpp source,
and the model weights. After the model is downloaded, inference can run offline.
The phone supplies the CPU, memory, and storage; this is not cloud inference.

## Requirements and limits

- Termux from a trusted distribution, with enough free storage for the build
  tree and the Qwen3-0.6B Q8_0 GGUF (about 639 MB, plus build files).
- A device capable of compiling llama.cpp. The build is deliberately limited
  to one job to reduce memory pressure, so it may take time.
- This baseline uses CPU inference (`-ngl 0`) and a 2,048-token context.
  Performance and stability vary by device. Stop other heavy processes if the
  build or model load is killed by Android.
- The Q8_0 model is an external GGUF backend. It is not a SIMBA-native
  `.simba` checkpoint and does not prove that SIMBA trained Qwen.

## Setup

Run from the SIMBA repository root:

```sh
bash scripts/termux-local-qwen.sh setup
```

This installs Termux build tools, builds the `llama-server` executable from
the upstream llama.cpp source, and installs SIMBA into a local Python virtual
environment. It does not change SIMBA's Python or C++ source code.

## Start local inference

```sh
bash scripts/termux-local-qwen.sh serve
```

The first launch downloads `Qwen/Qwen3-0.6B-GGUF:Q8_0` from Hugging Face.
The server binds only to `127.0.0.1:8080`; do not change this to a public
interface. Keep this Termux session open while using SIMBA.

## Verify SIMBA's provider adapter

Open a second Termux session, return to the repository root, and run:

```sh
bash scripts/termux-local-qwen.sh smoke
```

A successful real request prints the model response and
`SIMBA TERMUX LOCAL QWEN SMOKE: PASS`. This proves the local server and
SIMBA's adapter exchanged a real response. It does not certify general-purpose
assistant quality, reasoning quality, or multimodal capability.

## Configuration

The default model, loopback host, and port are intentionally conservative.
You can override the model or port before starting the server:

```sh
SIMBA_QWEN_MODEL='Qwen/Qwen3-0.6B-GGUF:Q8_0' SIMBA_QWEN_PORT=8080 bash scripts/termux-local-qwen.sh serve
```

The smoke command uses the same configured port and the default model alias.
No API key is configured or required for this loopback connection.

## Troubleshooting

- If CMake cannot find CURL, confirm that Termux's `libcurl` package installed,
  then rerun setup.
- If compilation is killed, free device memory and retry; the build uses one
  parallel job. Do not increase parallelism on a memory-constrained device.
- If model loading is killed or the device becomes unstable, stop the server.
  The Q8_0 model and runtime need substantial memory; this baseline may not fit
  every Android device.
- If the smoke test cannot connect, verify the server is still running and
  listening on loopback port 8080.
- Keep the model and build artifacts out of Git; they are large generated files.
