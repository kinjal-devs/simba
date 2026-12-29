"""Version-1 SIMBA binary exporter (little-endian, FP32 reference weights)."""

from __future__ import annotations

import argparse
import struct
from pathlib import Path
from typing import BinaryIO

import torch

from simba_core.tokenizer import Tokenizer
from simba_core.training.checkpoint import load_checkpoint

MAGIC = b"SIMBA01\0"
VERSION = 1


def _write_u32(stream: BinaryIO, value: int) -> None:
    stream.write(struct.pack("<I", value))


def _write_tensor(stream: BinaryIO, name: str, tensor: torch.Tensor) -> None:
    encoded = name.encode("utf-8")
    value = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if len(encoded) > 65535 or value.ndim == 0 or value.ndim > 8:
        raise ValueError(f"unsupported tensor metadata: {name}")
    stream.write(struct.pack("<H", len(encoded)))
    stream.write(encoded)
    stream.write(struct.pack("<B", value.ndim))
    for dimension in value.shape:
        _write_u32(stream, int(dimension))
    flat = value.reshape(-1).tolist()
    byte_count = len(flat) * 4
    stream.write(struct.pack("<Q", byte_count))
    for start in range(0, len(flat), 8192):
        chunk = flat[start : start + 8192]
        stream.write(struct.pack(f"<{len(chunk)}f", *chunk))


def export_checkpoint(checkpoint_path: str | Path, tokenizer_path: str | Path, output_path: str | Path) -> Path:
    """Export a training checkpoint and matching BPE tokenizer to SIMBA v1."""
    model, _ = load_checkpoint(checkpoint_path, map_location="cpu")
    tokenizer = Tokenizer.load(tokenizer_path)
    config = model.config
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError(f"tokenizer vocabulary ({tokenizer.vocab_size}) does not match model vocabulary ({config.vocab_size})")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()
    with destination.open("wb") as stream:
        stream.write(MAGIC)
        _write_u32(stream, VERSION)
        for value in (config.vocab_size, config.context_length, config.d_model, config.n_layers, config.n_heads, config.n_kv_heads, len(tokenizer.merges)):
            _write_u32(stream, value)
        stream.write(struct.pack("<f", config.rope_theta))
        for merge in tokenizer.merges:
            _write_u32(stream, merge.left_id)
            _write_u32(stream, merge.right_id)
        _write_u32(stream, len(state))
        for name, tensor in state.items():
            _write_tensor(stream, name, tensor)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a SIMBA checkpoint to .simba")
    parser.add_argument("checkpoint")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = export_checkpoint(args.checkpoint, args.tokenizer, args.output)
    print(f"Exported SIMBA model to {result} ({result.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
