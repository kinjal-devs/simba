""""Deterministic text-generation benchmark runner for SIMBA checkpoints."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from simba_core.tokenizer import BOS_ID, EOS_ID, Tokenizer
from simba_core.training.checkpoint import load_checkpoint
from simba_core.training.generation import generate_tokens


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def _token_f1(prediction: str, reference: str) -> float:
    predicted = _normalize(prediction).split()
    expected = _normalize(reference).split()
    if not predicted or not expected:
        return float(predicted == expected)
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    if not overlap:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall)


def load_benchmark(path: str | Path) -> list[dict[str, str]]:
    examples: list[dict[str, str]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_number}: invalid JSON: {exc.msg}") from exc
        if not isinstance(item, dict):
            raise TypeError(f"line {line_number}: expected a JSON object")
        prompt = item.get("prompt")
        reference = item.get("reference") or item.get("expected")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"line {line_number}: prompt must be non-empty text")
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError(f"line {line_number}: reference/expected must be non-empty text")
        example = {"prompt": prompt.strip(), "reference": reference.strip()}
        if "task" in item:
            task = item["task"]
            if not isinstance(task, str) or not task.strip():
                raise ValueError(f"line {line_number}: task must be non-empty text")
            example["task"] = task.strip()
        examples.append(example)
    if not examples:
        raise ValueError("benchmark file contains no examples")
    return examples


def run_benchmark(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    examples: list[dict[str, str]],
    *,
    max_new_tokens: int = 64,
    device: str = "cpu",
) -> dict[str, Any]:
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    model, _ = load_checkpoint(checkpoint_path, map_location=device)
    tokenizer = Tokenizer.load(tokenizer_path)
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError("tokenizer vocabulary does not match checkpoint model")
    model.eval()
    rows = []
    for index, example in enumerate(examples):
        prompt_ids = tokenizer.encode(example["prompt"])
        prompt_ids = ([BOS_ID] + prompt_ids)[-model.config.context_length:]
        if not prompt_ids:
            prompt_ids = [BOS_ID]
        input_ids = torch.tensor([prompt_ids], dtype=torch.long)
        output = generate_tokens(
            model, input_ids, max_new_tokens=max_new_tokens, eos_token_id=EOS_ID,
        )[0].tolist()
        generated = tokenizer.decode(output[len(prompt_ids):], errors="replace")
        reference = example["reference"]
        rows.append({
            "index": index,
            "prompt": example["prompt"],
            "reference": reference,
            "task": example.get("task", "unspecified"),
            "generated": generated,
            "exact_match": _normalize(generated) == _normalize(reference),
            "token_f1": _token_f1(generated, reference),
        })
    count = len(rows)
    return {
        "format": "simba-generation-benchmark",
        "version": 1,
        "split": "benchmark",
        "examples": count,
        "exact_match_accuracy": sum(row["exact_match"] for row in rows) / count,
        "mean_token_f1": sum(row["token_f1"] for row in rows) / count,
        "max_new_tokens": max_new_tokens,
        "device": device,
        "results": rows,
    }
}
"