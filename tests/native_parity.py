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



def sanitize_utf8(data: bytes) -> str:
    """Mirror the native runtime's byte-for-byte UTF-8 replacement policy."""
    replacement = b"\xef\xbf\xbd"
    output = bytearray()
    index = 0
    while index < len(data):
        lead = data[index]
        if lead <= 0x7F:
            output.append(lead)
            index += 1
            continue
        if 0xC2 <= lead <= 0xDF:
            count, codepoint = 2, lead & 0x1F
        elif 0xE0 <= lead <= 0xEF:
            count, codepoint = 3, lead & 0x0F
        elif 0xF0 <= lead <= 0xF4:
            count, codepoint = 4, lead & 0x07
        else:
            output.extend(replacement)
            index += 1
            continue
        if index + count > len(data):
            output.extend(replacement)
            break
        valid = 1
        while valid < count and data[index + valid] & 0xC0 == 0x80:
            codepoint = (codepoint << 6) | (data[index + valid] & 0x3F)
            valid += 1
        if valid != count:
            output.extend(replacement)
            index += 1
            continue
        invalid = (
            (count == 3 and codepoint < 0x800)
            or (count == 4 and codepoint < 0x10000)
            or 0xD800 <= codepoint <= 0xDFFF
            or codepoint > 0x10FFFF
        )
        if invalid:
            output.extend(replacement)
            index += 1
            continue
        output.extend(data[index : index + count])
        index += count
    return output.decode("utf-8")

def main() -> None:
    logits_executable = Path(sys.argv[1]).resolve()
    artifact = Path(sys.argv[2]).resolve()
    tokenizer_executable = logits_executable.with_name("simba-tokenizer")
    generator_executable = logits_executable.with_name("simba-generate")
    checkpoint = artifact.with_suffix(".pt")
    tokenizer_path = artifact.with_suffix(".json")
    runtime_smoke_executable = logits_executable.with_name("simba_runtime_smoke")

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
    subprocess.run([str(runtime_smoke_executable), str(artifact)], check=True)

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
    # Runtime output is the retained sliding window plus the final generated token.
    expected_window = reference_ids[-(config.context_length + 1) :]
    expected_text = sanitize_utf8(tokenizer.decode_bytes(expected_window))
    generated_result = subprocess.run(
        [str(generator_executable), str(artifact), "SIMBA", "40"],
        check=True, capture_output=True, text=True, encoding="utf-8", errors="strict"
    )
    generated = generated_result.stdout.removesuffix("\n")
    generated.encode("utf-8", errors="strict")
    if generated != expected_text:
        actual_ids = tokenizer.encode(generated)
        expected_ids = reference_ids
        mismatch = next(
            (i for i, (left, right) in enumerate(zip(actual_ids, expected_ids)) if left != right),
            min(len(actual_ids), len(expected_ids)),
        )
        raise AssertionError(
            "cached native generation differs from the PyTorch reference: "
            f"first_token_mismatch={mismatch}, "
            f"native_ids={actual_ids[max(0, mismatch - 3):mismatch + 5]}, "
            f"reference_ids={expected_ids[max(0, mismatch - 3):mismatch + 5]}, "
            f"native_text={generated!r}, reference_text={expected_text!r}"
        )
    print(
        "Python/C++ parity: PASS "
        f"(vocab={config.vocab_size}, layers={config.n_layers}, "
        "BPE IDs, decoded bytes, logits, KV cache, context rollover, UTF-8 generation)"
    )


if __name__ == "__main__":
    main()
