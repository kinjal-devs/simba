"""Reproducible prompt-based generation checks for SIMBA language learning.

The metrics are diagnostics, not a substitute for human or expert quality review.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from simba_core.tokenizer import EOS_ID, Tokenizer
from simba_core.training.checkpoint import load_checkpoint
from simba_core.training.generation import generate_tokens


def _ngrams(words: list[str], size: int) -> list[tuple[str, ...]]:
    return [tuple(words[index:index + size]) for index in range(max(0, len(words) - size + 1))]


def text_diagnostics(prompt: str, generated: str) -> dict[str, Any]:
    """Return transparent surface-level diagnostics; do not infer semantic quality."""
    words = re.findall(r"[\w']+", generated.casefold(), flags=re.UNICODE)
    bigrams = _ngrams(words, 2)
    trigrams = _ngrams(words, 3)
    distinct_2 = len(set(bigrams)) / len(bigrams) if bigrams else 0.0
    repeated_trigram_ratio = (
        (len(trigrams) - len(set(trigrams))) / len(trigrams) if trigrams else 0.0
    )
    normalized_output = " ".join(generated.casefold().split())
    normalized_prompt = " ".join(prompt.casefold().split())
    return {
        "word_count": len(words),
        "distinct_2": distinct_2,
        "repeated_trigram_ratio": repeated_trigram_ratio,
        "empty": not bool(generated.strip()),
        "exact_prompt_copy": bool(normalized_prompt) and normalized_output == normalized_prompt,
    }


def load_prompt_records(path: str | Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_number}: invalid JSON") from exc
        if not isinstance(record, dict) or not isinstance(record.get("prompt"), str):
            raise ValueError(f"line {line_number}: expected an object with a prompt string")
        prompt = record["prompt"].strip()
        if not prompt:
            raise ValueError(f"line {line_number}: prompt must not be empty")
        records.append({"prompt": prompt, "category": str(record.get("category", "general"))})
    if not records:
        raise ValueError("prompt suite must contain at least one prompt")
    return records


def evaluate_generation(
    checkpoint: str | Path,
    tokenizer_path: str | Path,
    prompts_path: str | Path,
    *,
    max_new_tokens: int = 64,
    device: str = "cpu",
) -> dict[str, Any]:
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    model, _ = load_checkpoint(checkpoint, map_location=device)
    tokenizer = Tokenizer.load(tokenizer_path)
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError("tokenizer vocabulary does not match checkpoint model")
    model.to(torch.device(device))
    records = load_prompt_records(prompts_path)
    results = []
    for record in records:
        prompt_ids = tokenizer.encode(record["prompt"])
        if not prompt_ids:
            raise ValueError("prompt encoded to an empty token sequence")
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        generated_ids = generate_tokens(
            model,
            input_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=EOS_ID,
        )[0, len(prompt_ids):].tolist()
        text = tokenizer.decode(generated_ids)
        results.append({
            "category": record["category"],
            "prompt": record["prompt"],
            "generation": text,
            "diagnostics": text_diagnostics(record["prompt"], text),
        })
    count = len(results)
    return {
        "checkpoint": str(checkpoint),
        "prompt_count": count,
        "max_new_tokens": max_new_tokens,
        "diagnostics": {
            "empty_rate": sum(item["diagnostics"]["empty"] for item in results) / count,
            "exact_prompt_copy_rate": sum(item["diagnostics"]["exact_prompt_copy"] for item in results) / count,
            "mean_word_count": sum(item["diagnostics"]["word_count"] for item in results) / count,
            "mean_distinct_2": sum(item["diagnostics"]["distinct_2"] for item in results) / count,
            "mean_repeated_trigram_ratio": sum(item["diagnostics"]["repeated_trigram_ratio"] for item in results) / count,
        },
        "results": results,
        "limitations": [
            "Surface diagnostics do not measure grammar, factuality, relevance, or story coherence.",
            "Review generations manually and compare checkpoints on the same held-out prompt suite.",
        ],
    }
