"""Bounded, resumable TinyStories pretraining for SIMBA's native Transformer.

Uses SIMBA's existing byte-BPE tokenizer, RMSNorm/RoPE/SwiGLU model,
checkpoint format, and .simba exporter. External providers are never called.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import time
from pathlib import Path

import torch
from simba_core.export.binary import export_checkpoint
from simba_core.model import ModelConfig, SIMBATransformer
from simba_core.tokenizer import EOS_ID, Tokenizer
from simba_core.training.checkpoint import load_checkpoint, save_checkpoint

PROMPTS = (
    "Once upon a time, a little fox",
    "Lily wanted to bake a cake, so she",
    "The rain stopped and the sun",
    "Tom lost his blue ball in the",
    "A tiny robot learned how to",
)


def token_blocks(tokenizer: Tokenizer, split: str, stories: int, block_size: int) -> torch.Tensor:
    """Read a bounded HF streaming split and pack independent fixed windows."""
    from datasets import load_dataset  # optional training dependency, loaded only for this runner

    dataset = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
    tokens: list[int] = []
    seen = 0
    for row in dataset:
        seen += 1
        text = row.get("text", "")
        if isinstance(text, str) and text.strip():
            tokens.extend(tokenizer.encode(text))
            tokens.append(EOS_ID)
        if seen >= stories:
            break
    width = block_size + 1
    usable = len(tokens) // width * width
    if usable < width:
        raise RuntimeError(f"{split} split yielded too few tokens for block_size={block_size}")
    return torch.tensor(tokens[:usable], dtype=torch.long).view(-1, width)


def batch_from(stream: torch.Tensor, batch_size: int, device: torch.device):
    rows = torch.randint(stream.shape[0], (batch_size,))
    values = stream[rows].to(device, non_blocking=True)
    return values[:, :-1], values[:, 1:]


@torch.no_grad()
def validation_loss(model, stream: torch.Tensor, device: torch.device, batch_size: int, batches: int) -> float:
    was_training = model.training
    model.eval()
    losses = []
    for index in range(min(batches, stream.shape[0])):
        values = stream[index:index + 1].to(device)
        _, loss = model(values[:, :-1], values[:, 1:])
        if loss is None or not torch.isfinite(loss):
            raise RuntimeError("validation produced a non-finite loss")
        losses.append(float(loss.item()))
    model.train(was_training)
    if not losses:
        raise RuntimeError("validation stream is empty")
    return sum(losses) / len(losses)


@torch.no_grad()
def generate(model, tokenizer: Tokenizer, prompt: str, device: torch.device, count: int) -> tuple[str, int]:
    model.eval()
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [1]
    generated: list[int] = []
    for _ in range(count):
        window = ids[-model.config.context_length:]
        logits, _ = model(torch.tensor([window], dtype=torch.long, device=device))
        next_id = int(logits[0, -1].argmax().item())
        generated.append(next_id)
        ids.append(next_id)
        if next_id == EOS_ID:
            break
    return tokenizer.decode(generated, errors="replace"), len(generated)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True, help="existing SIMBA BPE JSON")
    parser.add_argument("--work-dir", type=Path, default=Path("simba_weekend"))
    parser.add_argument("--train-stories", type=int, default=80000)
    parser.add_argument("--validation-stories", type=int, default=2000)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-steps", type=int, default=2500, help="absolute target step, including resumed steps")
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cpp-logits", type=Path, help="optional built simba-logits executable for real parity")
    parser.add_argument("--parity-tolerance", type=float, default=2e-4)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    positive = (args.train_stories, args.validation_stories, args.layers, args.width, args.heads,
                args.block_size, args.batch_size, args.gradient_accumulation, args.max_steps,
                args.save_every, args.eval_every)
    if any(value <= 0 for value in positive):
        raise SystemExit("all sizes, intervals, and max-steps must be positive")
    if args.width % args.heads or (args.width // args.heads) % 2:
        raise SystemExit("width must be divisible by heads and head dimension must be even")
    if args.parity_tolerance <= 0:
        raise SystemExit("--parity-tolerance must be positive")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = Tokenizer.load(args.tokenizer)
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=args.block_size,
        d_model=args.width,
        n_layers=args.layers,
        n_heads=args.heads,
        n_kv_heads=args.heads,
        dropout=0.0,
    )
    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    checkpoint = work / "checkpoints" / "latest.pt"
    best_checkpoint = work / "checkpoints" / "best.pt"
    tokenizer_copy = work / "tokenizer.json"
    tokenizer.save(tokenizer_copy)

    cache = work / "data"
    cache.mkdir(exist_ok=True)
    train_cache, val_cache = cache / "train.pt", cache / "validation.pt"
    if train_cache.exists() and val_cache.exists():
        train_stream = torch.load(train_cache, map_location="cpu", weights_only=True)
        val_stream = torch.load(val_cache, map_location="cpu", weights_only=True)
    else:
        train_stream = token_blocks(tokenizer, "train", args.train_stories, args.block_size)
        val_stream = token_blocks(tokenizer, "validation", args.validation_stories, args.block_size)
        torch.save(train_stream, train_cache)
        torch.save(val_stream, val_cache)
    digest = hashlib.sha256(
        train_stream.numpy().tobytes() + val_stream.numpy().tobytes()
    ).hexdigest()

    model = SIMBATransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.1)
    scaler_type = getattr(torch.amp, "GradScaler", None)
    if scaler_type is None:
        scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    else:
        try:
            scaler = scaler_type("cuda", enabled=device.type == "cuda")
        except TypeError:  # compatibility with early torch.amp releases
            scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    start_step = 0
    best_loss = math.inf
    if args.resume:
        if not checkpoint.exists():
            raise SystemExit("--resume requested but no latest checkpoint exists")
        restored, payload = load_checkpoint(checkpoint, map_location=device)
        if restored.config != config:
            raise SystemExit("checkpoint configuration does not match requested training configuration")
        if payload.get("data_fingerprint") != digest:
            raise SystemExit("cached dataset fingerprint differs from checkpoint; refusing unsafe resume")
        model.load_state_dict(restored.state_dict(), strict=True)
        optimizer.load_state_dict(payload["optimizer_state"])
        if payload.get("scaler_state"):
            scaler.load_state_dict(payload["scaler_state"])
        start_step = int(payload.get("step", 0))
        best_loss = float(payload.get("best_validation_loss", math.inf))
        print(f"resumed_step={start_step}")

    if start_step >= args.max_steps:
        print(f"target already reached: step={start_step}")
    model.train()
    started = time.perf_counter()
    for step in range(start_step + 1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(args.gradient_accumulation):
            inputs, targets = batch_from(train_stream, args.batch_size, device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                _, loss = model(inputs, targets)
                if loss is None or not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite training loss at step {step}")
                scaled_loss = loss / args.gradient_accumulation
            scaler.scale(scaled_loss).backward()
            total_loss += float(loss.detach().cpu()) / args.gradient_accumulation
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step == 1 or step % 50 == 0:
            print(f"step={step}/{args.max_steps} train_loss={total_loss:.5f}")
        if step % args.eval_every == 0 or step == args.max_steps:
            val_loss = validation_loss(model, val_stream, device, args.batch_size, 20)
            print(f"step={step} validation_loss={val_loss:.5f} perplexity={math.exp(min(val_loss, 20)):.3f}")
            if val_loss < best_loss:
                best_loss = val_loss
                save_checkpoint(best_checkpoint, model, optimizer=optimizer, epoch=0, step=step,
                                data_fingerprint=digest, scaler=scaler)
            model.train()
        if step % args.save_every == 0 or step == args.max_steps:
            save_checkpoint(checkpoint, model, optimizer=optimizer, epoch=0, step=step,
                            data_fingerprint=digest, scaler=scaler)
            # Keep the best metric in the checkpoint payload without changing model weights.
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            payload["best_validation_loss"] = best_loss
            torch.save(payload, checkpoint)

    elapsed = max(time.perf_counter() - started, 1e-6)
    final_loss = validation_loss(model, val_stream, device, args.batch_size, 20)
    save_checkpoint(checkpoint, model, optimizer=optimizer, epoch=0, step=args.max_steps,
                    data_fingerprint=digest, scaler=scaler)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    payload["best_validation_loss"] = min(best_loss, final_loss)
    torch.save(payload, checkpoint)
    if final_loss < best_loss:
        save_checkpoint(best_checkpoint, model, optimizer=optimizer, epoch=0, step=args.max_steps,
                        data_fingerprint=digest, scaler=scaler)

    native_samples = []
    for prompt in PROMPTS:
        completion, count = generate(model, tokenizer, prompt, device, 32)
        native_samples.append({"prompt": prompt, "completion": completion, "generated_tokens": count})
    native_report = {
        "track": "native_llm",
        "origin": "simba_native_checkpoint",
        "checkpoint": str(checkpoint),
        "architecture": config.to_dict(),
        "step": args.max_steps,
        "validation_loss": final_loss,
        "dataset_fingerprint_sha256": digest,
        "perplexity": math.exp(min(final_loss, 20)),
        "training_seconds": round(elapsed, 2),
        "device": str(device),
        "amp_fp16": device.type == "cuda",
        "samples": native_samples,
        "quality_claim": "baseline_training_evidence_only",
    }
    eval_dir = work / "eval"
    eval_dir.mkdir(exist_ok=True)
    (eval_dir / "native_report.json").write_text(json.dumps(native_report, indent=2) + "\n", encoding="utf-8")
    external_report = {
        "track": "external_llm",
        "origin": "not_run",
        "isolated_from_native": True,
        "status": "not_configured_by_native_training_run",
        "samples": [],
    }
    (eval_dir / "external_report.json").write_text(json.dumps(external_report, indent=2) + "\n", encoding="utf-8")

    model.eval()
    parity_ids = tokenizer.encode(PROMPTS[0])[-config.context_length:]
    with torch.no_grad():
        reference_logits, _ = model(torch.tensor([parity_ids], dtype=torch.long, device=device))
    expected = reference_logits[0, -1].float().cpu()
    simba_file = work / "simba-trained.simba"
    export_checkpoint(checkpoint, tokenizer_copy, simba_file)
    parity = {
        "status": "not_run_cpp_executable_not_supplied",
        "prompt_ids": parity_ids,
        "pytorch_last_token_logits": expected.tolist(),
        "tolerance": args.parity_tolerance,
        "artifact": str(simba_file),
    }
    if args.cpp_logits is not None:
        completed = subprocess.run(
            [str(args.cpp_logits), str(simba_file), *map(str, parity_ids)],
            check=True, capture_output=True, text=True, timeout=120,
        )
        actual = torch.tensor([float(value) for value in completed.stdout.split()], dtype=torch.float32)
        if actual.shape != expected.shape:
            raise RuntimeError(f"C++ logits shape mismatch: {actual.shape} != {expected.shape}")
        max_diff = float((actual - expected).abs().max().item())
        parity.update({"status": "passed" if max_diff <= args.parity_tolerance else "failed",
                       "max_logit_diff": max_diff})
        if max_diff > args.parity_tolerance:
            raise RuntimeError(f"C++ parity failed: max_logit_diff={max_diff}")
    (work / "parity").mkdir(exist_ok=True)
    (work / "parity" / "parity_report.json").write_text(json.dumps(parity, indent=2) + "\n", encoding="utf-8")
    print(f"checkpoint={checkpoint}")
    print(f"native_report={eval_dir / 'native_report.json'}")
    print(f"external_report={eval_dir / 'external_report.json'}")
    print(f"parity_report={work / 'parity' / 'parity_report.json'}")


if __name__ == "__main__":
    main()
