"""Build a tiny checkpoint and compare C++ logits with PyTorch logits."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import torch

from simba_core.export.binary import export_checkpoint
from simba_core.model import ModelConfig, SIMBATransformer
from simba_core.tokenizer import Tokenizer
from simba_core.training.checkpoint import save_checkpoint


def main() -> None:
    executable = Path(sys.argv[1]).resolve()
    artifact = Path(sys.argv[2]).resolve()
    checkpoint = artifact.with_suffix(".pt")
    tokenizer_path = artifact.with_suffix(".json")
    torch.manual_seed(2026)
    config = ModelConfig(vocab_size=260, context_length=12, d_model=16, n_layers=2, n_heads=4, n_kv_heads=2)
    model = SIMBATransformer(config).eval()
    Tokenizer().save(tokenizer_path)
    save_checkpoint(checkpoint, model)
    export_checkpoint(checkpoint, tokenizer_path, artifact)
    ids = [4 + ord(ch) for ch in "SIMBA"]
    completed = subprocess.run([str(executable), str(artifact), *map(str, ids)], check=True, capture_output=True, text=True)
    actual = torch.tensor([float(item) for item in completed.stdout.split()], dtype=torch.float32)
    with torch.no_grad():
        expected, _ = model(torch.tensor([ids], dtype=torch.long))
    torch.testing.assert_close(actual, expected[0, -1], rtol=2e-4, atol=2e-5)
    print(f"Python/C++ logits parity: PASS (vocab={config.vocab_size}, layers={config.n_layers})")


if __name__ == "__main__":
    main()
