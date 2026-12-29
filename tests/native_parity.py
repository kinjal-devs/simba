"""Verify Python/C++ logits, BPE token IDs, byte decoding, and UTF-8 output."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import torch

from simba_core.export.binary import export_checkpoint
from simba_core.model import ModelConfig, SIMBATransformer
from simba_core.tokenizer import BPETrainer
from simba_core.training.checkpoint import save_checkpoint


def run_text(args: list[str]) -> str:
    completed = subprocess.run(
        args, check=True, capture_output=True, text=True, encoding="utf-8", errors="strict"
    )
    return completed.stdout.strip()


def main() -> None:
    logits_executable = Path(sys.argv[1]).resolve()
    artifact = Path(sys.argv[2]).resolve()
    tokenizer_executable = logits_executable.with_name("simba-tokenizer")
    generator_executable = logits_executable.with_name("simba-generate")
    checkpoint = artifact.with_suffix(".pt")
    tokenizer_path = artifact.with_suffix(".json")

    torch.manual_seed(2026)
    tokenizer = BPETrainer(vocab_size=280, min_frequency=1).train(
        ["SIMBA tokenizer parity नमस्ते 🙂 café — UTF-8"] * 3
    )
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=32,
        d_model=16,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
    )
    model = SIMBATransformer(config).eval()
    tokenizer.save(tokenizer_path)
    save_checkpoint(checkpoint, model)
    export_checkpoint(checkpoint, tokenizer_path, artifact)

    sample = "SIMBA — नमस्ते 🙂 café"
    expected_ids = tokenizer.encode(sample)
    actual_ids_text = run_text(
        [str(tokenizer_executable), str(artifact), "encode", sample]
    )
    actual_ids = [int(item) for item in actual_ids_text.split()]
    if actual_ids != expected_ids:
        raise AssertionError(f"Python/C++ BPE token mismatch: {expected_ids} != {actual_ids}")

    probe_ids = [0, 1, 2, 3, *expected_ids]
    expected_bytes = tokenizer.decode_bytes(probe_ids).hex()
    actual_bytes = run_text(
        [str(tokenizer_executable), str(artifact), "decode", *map(str, probe_ids)]
    )
    if actual_bytes != expected_bytes:
        raise AssertionError("Python/C++ decoded bytes do not match")

    prompt_ids = tokenizer.encode("SIMBA")
    completed = subprocess.run(
        [str(logits_executable), str(artifact), *map(str, prompt_ids)],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="strict",
    )
    actual = torch.tensor(
        [float(item) for item in completed.stdout.split()], dtype=torch.float32
    )
    cached_output = run_text(
        [str(logits_executable), str(artifact), "--cached", *map(str, prompt_ids)]
    )
    cached = torch.tensor(
        [float(item) for item in cached_output.split()], dtype=torch.float32
    )
    with torch.no_grad():
        expected, _ = model(torch.tensor([prompt_ids], dtype=torch.long))
    torch.testing.assert_close(actual, expected[0, -1], rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(cached, expected[0, -1], rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(cached, actual, rtol=2e-4, atol=2e-5)

    # Compare cached generation with the uncached PyTorch reference, including
    # context-window rollover after the generated sequence exceeds context_length.
    reference_ids = list(tokenizer.encode("SIMBA"))
    with torch.no_grad():
        for _ in range(40):
            window = reference_ids[-config.context_length :]
            reference_logits, _ = model(torch.tensor([window], dtype=torch.long))
            next_id = int(reference_logits[0, -1].argmax().item())
            reference_ids.append(next_id)
            if next_id == 2:
                break
    expected_text = tokenizer.decode_bytes(reference_ids).decode("utf-8", errors="replace")
    generated_result = subprocess.run(
        [str(generator_executable), str(artifact), "SIMBA", "40"],
        check=True, capture_output=True, text=True, encoding="utf-8", errors="strict"
    )
    generated = generated_result.stdout.removesuffix("\n")
    generated.encode("utf-8", errors="strict")
    if generated != expected_text:
        raise AssertionError("cached native generation differs from the PyTorch reference")
    print(
        "Python/C++ parity: PASS "
        f"(vocab={config.vocab_size}, layers={config.n_layers}, "
        "BPE IDs, decoded bytes, logits, KV cache, context rollover, UTF-8 generation)"
    )


if __name__ == "__main__":
    main()
