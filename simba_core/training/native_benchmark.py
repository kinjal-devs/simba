"""Measure native SIMBA generation latency and basic output health."""

from __future__ import annotations

import math
import subprocess
import time
from pathlib import Path
from typing import Any


def benchmark_native_generation(
    executable: str | Path,
    model_path: str | Path,
    prompt: str,
    *,
    max_new_tokens: int = 64,
    repeats: int = 3,
    timeout_seconds: float = 120.0,
) -> dict[str, Any]:
    """Run the native generator repeatedly and report latency/output pathologies."""
    if not prompt.strip():
        raise ValueError("prompt must be non-empty")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be finite and positive")
    binary = Path(executable)
    model = Path(model_path)
    if not binary.is_file():
        raise FileNotFoundError(binary)
    if not model.is_file():
        raise FileNotFoundError(model)

    samples: list[dict[str, Any]] = []
    for index in range(repeats):
        started = time.perf_counter()
        completed = subprocess.run(
            [str(binary), str(model), prompt, str(max_new_tokens)],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
        )
        elapsed = time.perf_counter() - started
        output = completed.stdout.strip()
        words = output.split()
        repeated = sum(words[position] == words[position - 1] for position in range(1, len(words)))
        samples.append({
            "run": index + 1,
            "seconds": elapsed,
            "output_characters": len(output),
            "output_words": len(words),
            "empty_output": not bool(output),
            "adjacent_repeat_fraction": repeated / max(1, len(words) - 1),
            "stderr": completed.stderr.strip(),
            "output": output,
        })
    durations = [sample["seconds"] for sample in samples]
    return {
        "format": "simba-native-inference-benchmark",
        "version": 1,
        "executable": str(binary),
        "model": str(model),
        "prompt": prompt,
        "max_new_tokens": max_new_tokens,
        "runs": repeats,
        "mean_latency_seconds": sum(durations) / len(durations),
        "min_latency_seconds": min(durations),
        "max_latency_seconds": max(durations),
        "empty_outputs": sum(sample["empty_output"] for sample in samples),
        "samples": samples,
        "limitations": [
            "Latency includes process startup and is not a hardware-independent throughput score.",
            "Output word counts are not model token counts.",
            "A successful process exit does not establish generation quality.",
        ],
    }
