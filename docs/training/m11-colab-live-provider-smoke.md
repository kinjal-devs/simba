# M11 — Live provider smoke test in free Colab

This is the first real-endpoint acceptance check for SIMBA's existing
`OpenAICompatibleProvider`. It runs the model server and SIMBA client inside
the **same Colab runtime**, so no public tunnel, external API key, phone compute,
or paid hosting is required.

## Model choice

Start with the official `Qwen/Qwen3-0.6B-GGUF:Q8_0` model. Its model card lists
Apache-2.0 licensing, a 0.6B parameter count, a 32,768-token context window and
a 639 MB Q8_0 artifact. It documents llama.cpp's OpenAI-compatible server.
Use the 1.7B model only after this baseline passes; free Colab resources vary.

## Run in Google Colab

1. Open a new Python notebook in Colab and select a runtime.
2. Paste the entire cell below into one code cell and run it.
3. Keep the runtime active until it prints `SIMBA LIVE PROVIDER SMOKE: PASS`.

The cell installs the SIMBA package from the public repository, installs the
official llama.cpp command-line app, starts a loopback-only server, waits for
health, sends a real chat request through SIMBA's provider and shuts the server
down. It does not create a public URL.

```python
import pathlib, shutil, subprocess, sys, time, urllib.request

ROOT = pathlib.Path("/content/simba")
MODEL = "Qwen/Qwen3-0.6B-GGUF:Q8_0"
MODEL_ALIAS = "simba-qwen3-0.6b"
LOG = pathlib.Path("/content/simba-llama-server.log")

# Get SIMBA source and install its dependency-free package.
if not ROOT.exists():
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/kinjal-devs/simba.git", str(ROOT)],
        check=True,
    )
subprocess.run([sys.executable, "-m", "pip", "install", "-e", str(ROOT)], check=True)

# Install the official llama.cpp app using the command documented by Qwen.
subprocess.run(
    ["bash", "-lc", "set -euo pipefail; curl -LsSf https://llama.app/install.sh | sh"],
    check=True,
)
llama = shutil.which("llama")
if llama is None:
    for candidate in (pathlib.Path.home() / ".local/bin/llama", pathlib.Path("/usr/local/bin/llama")):
        if candidate.exists():
            llama = str(candidate)
            break
if llama is None:
    raise RuntimeError("llama executable was not found after installation")

# Bind only to loopback; no ngrok, tunnel, or public ingress.
with LOG.open("w") as log:
    server = subprocess.Popen(
        [llama, "serve", "-hf", MODEL, "--alias", MODEL_ALIAS, "--host", "127.0.0.1", "--port", "8080", "--ctx-size", "4096", "--no-webui"],
        stdout=log,
        stderr=subprocess.STDOUT,
    )

try:
    deadline = time.time() + 900
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError("llama server exited early; inspect /content/simba-llama-server.log")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=3) as response:
                if response.status == 200:
                    break
        except Exception:
            time.sleep(5)
    else:
        raise TimeoutError("llama server did not become healthy within 15 minutes")

    from simba_core.providers import OpenAICompatibleProvider, ProviderRouter

    provider = OpenAICompatibleProvider(
        "http://127.0.0.1:8080",
        MODEL_ALIAS,
        timeout=180,
    )
    router = ProviderRouter()
    router.register(provider)
    result = router.chat(
        "openai-compatible",
        [{"role": "user", "content": "Reply with exactly: SIMBA provider connection works."}],
        temperature=0.0,
        max_tokens=48,
    )
    assert result.content.strip(), "provider returned empty content"
    print("Provider:", provider.name)
    print("Model:", result.model)
    print("Response:", result.content.strip())
    print("SIMBA LIVE PROVIDER SMOKE: PASS")
finally:
    server.terminate()
    try:
        server.wait(timeout=15)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait(timeout=5)
    subprocess.run([llama, "service", "stop"], check=False, capture_output=True)
```

## What counts as a pass

A pass means the real llama.cpp server became healthy and SIMBA's own provider
adapter received a non-empty chat-completion response. It does **not** establish
general model quality, persistent hosting, native `.simba` inference, or
physical Android acceptance.

If it fails, retain the notebook error and `/content/simba-llama-server.log`.
Do not publish the loopback endpoint or add a public tunnel. Colab resources
and runtime duration are not guaranteed.
