#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${SIMBA_LLAMA_CPP_DIR:-$HOME/.local/src/llama.cpp}"
BUILD_DIR="$LLAMA_DIR/build"
LLAMA_SERVER="$BUILD_DIR/bin/llama-server"
MODEL="${SIMBA_QWEN_MODEL:-Qwen/Qwen3-0.6B-GGUF:Q8_0}"
MODEL_ALIAS="simba-qwen3-0.6b"
HOST="127.0.0.1"
PORT="${SIMBA_QWEN_PORT:-8080}"

usage() {
  printf 'Usage: %s {setup|serve|smoke}\n' "$0"
}

setup() {
  pkg install -y python git cmake clang make libcurl
  mkdir -p "$(dirname "$LLAMA_DIR")"
  if [ ! -d "$LLAMA_DIR/.git" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
  else
    printf 'Using existing llama.cpp checkout: %s\n' "$LLAMA_DIR"
  fi

  cmake -S "$LLAMA_DIR" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=OFF \
    -DGGML_OPENMP=OFF \
    -DLLAMA_CURL=ON \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=ON
  cmake --build "$BUILD_DIR" --target llama-server --parallel 1

  python -m venv "$ROOT/.venv"
  "$ROOT/.venv/bin/python" -m pip install --no-deps -e "$ROOT"
  printf '\nSETUP COMPLETE. Start the local model with:\n  bash scripts/termux-local-qwen.sh serve\n'
}

serve() {
  if [ ! -x "$LLAMA_SERVER" ]; then
    printf 'llama-server is missing. Run the setup command first.\n' >&2
    exit 1
  fi
  printf 'Starting %s on http://%s:%s (loopback only).\n' "$MODEL" "$HOST" "$PORT"
  printf 'The first launch downloads the GGUF model; keep this session running.\n'
  exec "$LLAMA_SERVER" -hf "$MODEL" --alias "$MODEL_ALIAS" \
    --host "$HOST" --port "$PORT" --ctx-size 2048 -ngl 0
}

smoke() {
  PYTHON="$ROOT/.venv/bin/python"
  if [ ! -x "$PYTHON" ]; then
    PYTHON="$(command -v python)"
  fi
  SIMBA_QWEN_PORT="$PORT" "$PYTHON" - <<'PY'
import os
from simba_core.providers import OpenAICompatibleProvider, ProviderRouter

provider = OpenAICompatibleProvider(
    "http://127.0.0.1:" + os.environ.get("SIMBA_QWEN_PORT", "8080"),
    "simba-qwen3-0.6b",
    timeout=180,
)
router = ProviderRouter()
router.register(provider)
result = router.chat(
    "openai-compatible",
    [{"role": "user", "content": "Reply with exactly: SIMBA local Termux inference works."}],
    temperature=0.0,
    max_tokens=48,
)
assert result.content.strip(), "local provider returned empty content"
print("Model:", result.model)
print("Response:", result.content.strip())
print("SIMBA TERMUX LOCAL QWEN SMOKE: PASS")
PY
}

case "${1:-}" in
  setup) setup ;;
  serve) serve ;;
  smoke) smoke ;;
  *) usage; exit 2 ;;
esac
