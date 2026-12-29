"""Held-out evaluation and supervised instruction-data utilities."""
from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from simba_core.model import SIMBATransformer
from simba_core.tokenizer import BOS_ID, EOS_ID, PAD_ID, Tokenizer


def evaluate_model(model: SIMBATransformer, dataset: Dataset, *, batch_size: int = 8, device: str | torch.device = "cpu") -> dict[str, int | float | None]:
    """Evaluate without gradients; aggregate by supervised token count."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    target_device = torch.device(device)
    model.to(target_device)
    was_training = model.training
    weighted_loss = 0.0
    token_count = batch_count = 0
    model.eval()
    try:
        with torch.no_grad():
            for inputs, targets in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0):
                inputs, targets = inputs.to(target_device), targets.to(target_device)
                count = int((targets != -100).sum().item())
                if not count:
                    continue
                _, loss = model(inputs, targets)
                if loss is None or not torch.isfinite(loss):
                    raise RuntimeError("evaluation produced a non-finite loss")
                weighted_loss += float(loss.item()) * count
                token_count += count
                batch_count += 1
    finally:
        model.train(was_training)
    mean = weighted_loss / token_count if token_count else None
    perplexity = math.exp(mean) if mean is not None and mean < 700 else None
    return {"loss": mean, "perplexity": perplexity, "token_count": token_count, "batch_count": batch_count}

def write_evaluation_report(report: Mapping[str, Any], path: str | Path) -> Path:
    """Write strict JSON atomically; non-finite numbers are rejected."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=destination.parent, prefix=destination.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = stream.name
            json.dump(dict(report), stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, destination)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    return destination

class InstructionDataset(Dataset):
    """Fixed-length examples with prompt targets masked and response targets trained."""
    def __init__(self, records: Sequence[Mapping[str, str]], tokenizer: Tokenizer, block_size: int):
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 2:
            raise ValueError("block_size must be an integer of at least 2")
        self.examples = []
        for index, record in enumerate(records):
            prompt = record.get("instruction") or record.get("prompt")
            response = record.get("response")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"record {index}: instruction/prompt must be non-empty text")
            if not isinstance(response, str) or not response.strip():
                raise ValueError(f"record {index}: response must be non-empty text")
            response_ids = tokenizer.encode(response.strip()) + [EOS_ID]
            if len(response_ids) > block_size - 1:
                raise ValueError(f"record {index}: response exceeds block_size")
            prompt_ids = tokenizer.encode("### Instruction:\n" + prompt.strip() + "\n### Response:\n")
            capacity = block_size - len(response_ids)
            prefix = [BOS_ID] + prompt_ids[-(capacity - 1):] if capacity > 1 else [BOS_ID]
            ids = prefix + response_ids
            inputs = ids[:-1]
            labels = [-100] * (len(prefix) - 1) + response_ids
            pad = block_size - len(inputs)
            inputs += [PAD_ID] * pad
            labels += [-100] * pad
            self.examples.append((torch.tensor(inputs, dtype=torch.long), torch.tensor(labels, dtype=torch.long)))
        if not self.examples:
            raise ValueError("instruction dataset must contain at least one record")

    @classmethod
    def from_jsonl(cls, path: str | Path, tokenizer: Tokenizer, block_size: int) -> InstructionDataset:
        records = []
        for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(item, dict):
                raise TypeError(f"line {number}: expected a JSON object")
            records.append(item)
        return cls(records, tokenizer, block_size)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]

def evaluate_checkpoint(checkpoint_path: str | Path, dataset: Dataset, *, batch_size: int = 8, device: str = "cpu") -> dict[str, int | float | None]:
    """Load and evaluate a checkpoint on an explicitly supplied held-out dataset."""
    from simba_core.training.checkpoint import load_checkpoint
    model, _ = load_checkpoint(checkpoint_path, map_location=device)
    return evaluate_model(model, dataset, batch_size=batch_size, device=device)