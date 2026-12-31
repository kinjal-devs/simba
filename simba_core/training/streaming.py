"""Bounded-memory Hugging Face text streaming for SIMBA pretraining.

The optional `datasets` dependency is imported only when a Hub stream is opened.
No dataset files are written locally by this module.
"""
from __future__ import annotations

import random
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, IterableDataset

from simba_core.model import SIMBATransformer
from simba_core.tokenizer import BPETrainer, Tokenizer
from simba_core.training.checkpoint import save_checkpoint


DEFAULT_DATASET_ID = "PleIAs/English-PD"


def open_huggingface_stream(
    dataset_id: str = DEFAULT_DATASET_ID,
    *,
    split: str = "train",
    shuffle_buffer: int = 1_000,
    seed: int = 42,
) -> Any:
    """Open a lazy Hub dataset stream; requires the optional datasets package."""
    if not dataset_id.strip():
        raise ValueError("dataset_id cannot be empty")
    if not split.strip():
        raise ValueError("split cannot be empty")
    if shuffle_buffer < 1:
        raise ValueError("shuffle_buffer must be positive")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Hub streaming requires the optional dependency: "
            "python -m pip install -e '.[stream]'"
        ) from exc

    # Read only the text column so Parquet shards with differing metadata schemas remain compatible.
    stream = load_dataset(dataset_id, split=split, streaming=True, columns=["text"])
    return stream.shuffle(seed=seed, buffer_size=shuffle_buffer)


def iter_text_records(
    records: Iterable[Mapping[str, Any]],
    *,
    text_column: str = "text",
    max_documents: int = 1_000,
    max_chars_per_document: int = 100_000,
    max_total_chars: int = 5_000_000,
) -> Iterator[str]:
    """Yield non-empty text with strict document and character limits."""
    if not text_column:
        raise ValueError("text_column cannot be empty")
    if max_documents < 1 or max_chars_per_document < 1 or max_total_chars < 1:
        raise ValueError("document and character limits must be positive")

    documents = 0
    total_chars = 0
    for record in records:
        if documents >= max_documents or total_chars >= max_total_chars:
            break
        value = record.get(text_column)
        if not isinstance(value, str):
            continue
        text = value.strip()
        if not text:
            continue
        remaining = max_total_chars - total_chars
        text = text[: min(max_chars_per_document, remaining)]
        if not text:
            break
        documents += 1
        total_chars += len(text)
        yield text


def sample_stream_for_tokenizer(
    records: Iterable[Mapping[str, Any]],
    *,
    text_column: str = "text",
    max_documents: int = 500,
    max_chars_per_document: int = 10_000,
    max_total_chars: int = 250_000,
) -> list[str]:
    """Collect a deliberately bounded sample for BPE; never materializes the full corpus."""
    return list(
        iter_text_records(
            records,
            text_column=text_column,
            max_documents=max_documents,
            max_chars_per_document=max_chars_per_document,
            max_total_chars=max_total_chars,
        )
    )


def train_tokenizer_from_stream_sample(
    records: Iterable[Mapping[str, Any]],
    *,
    vocab_size: int = 2_048,
    min_frequency: int = 2,
    text_column: str = "text",
    max_documents: int = 500,
    max_chars_per_document: int = 10_000,
    max_total_chars: int = 250_000,
) -> Tokenizer:
    """Train byte-BPE on a bounded sample from the training stream only."""
    sample = sample_stream_for_tokenizer(
        records,
        text_column=text_column,
        max_documents=max_documents,
        max_chars_per_document=max_chars_per_document,
        max_total_chars=max_total_chars,
    )
    if not sample:
        raise ValueError(f"stream contained no usable records in column {text_column!r}")
    return BPETrainer(vocab_size=vocab_size, min_frequency=min_frequency).train(sample)


class StreamingTokenBlocks(IterableDataset[tuple[torch.Tensor, torch.Tensor]]):
    """Create next-token windows lazily with bounded document and shuffle buffers."""

    def __init__(
        self,
        records: Iterable[Mapping[str, Any]],
        tokenizer: Tokenizer,
        *,
        block_size: int = 128,
        text_column: str = "text",
        max_documents: int = 10_000,
        max_chars_per_document: int = 100_000,
        max_total_chars: int = 100_000_000,
        chunk_chars: int = 8_192,
        max_examples: int = 10_000,
        shuffle_buffer: int = 256,
        seed: int = 42,
    ) -> None:
        super().__init__()
        limits = (
            block_size, max_documents, max_chars_per_document,
            max_total_chars, chunk_chars, max_examples, shuffle_buffer,
        )
        if any(value < 1 for value in limits):
            raise ValueError("all streaming limits must be positive")
        self.records = records
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.text_column = text_column
        self.max_documents = max_documents
        self.max_chars_per_document = max_chars_per_document
        self.max_total_chars = max_total_chars
        self.chunk_chars = chunk_chars
        self.max_examples = max_examples
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed

    def _windows(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        produced = 0
        for document in iter_text_records(
            self.records,
            text_column=self.text_column,
            max_documents=self.max_documents,
            max_chars_per_document=self.max_chars_per_document,
            max_total_chars=self.max_total_chars,
        ):
            for offset in range(0, len(document), self.chunk_chars):
                token_ids = self.tokenizer.encode(
                    document[offset : offset + self.chunk_chars], add_eos=True
                )
                width = self.block_size + 1
                for start in range(0, len(token_ids) - width + 1, self.block_size):
                    window = torch.tensor(token_ids[start : start + width], dtype=torch.long)
                    yield window[:-1], window[1:]
                    produced += 1
                    if produced >= self.max_examples:
                        return

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        rng = random.Random(self.seed)
        buffer: list[tuple[torch.Tensor, torch.Tensor]] = []
        for item in self._windows():
            if len(buffer) < self.shuffle_buffer:
                buffer.append(item)
                continue
            index = rng.randrange(len(buffer))
            yield buffer[index]
            buffer[index] = item
        rng.shuffle(buffer)
        yield from buffer



@torch.no_grad()
def evaluate_streaming_model(
    model: SIMBATransformer,
    dataset: StreamingTokenBlocks,
    *,
    max_batches: int = 20,
    batch_size: int = 2,
    device: str = "cpu",
) -> float | None:
    """Evaluate on a separate bounded stream without retaining its token IDs."""
    if max_batches < 1 or batch_size < 1:
        raise ValueError("max_batches and batch_size must be positive")
    target_device = torch.device(device)
    was_training = model.training
    model.to(target_device)
    model.eval()
    weighted_loss = 0.0
    token_count = 0
    try:
        loader = DataLoader(dataset, batch_size=batch_size, num_workers=0)
        for batch_index, (inputs, targets) in enumerate(loader):
            if batch_index >= max_batches:
                break
            inputs, targets = inputs.to(target_device), targets.to(target_device)
            count = targets.numel()
            _, loss = model(inputs, targets)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("streaming evaluation produced a missing or non-finite loss")
            weighted_loss += float(loss.detach().cpu()) * count
            token_count += count
    finally:
        model.train(was_training)
    return weighted_loss / token_count if token_count else None

def train_streaming_model(
    model: SIMBATransformer,
    dataset: StreamingTokenBlocks,
    *,
    max_steps: int,
    batch_size: int = 2,
    learning_rate: float = 3e-4,
    gradient_clip: float = 1.0,
    device: str = "cpu",
    checkpoint_path: str | Path | None = None,
) -> dict[str, float | int]:
    """Run a finite number of optimizer steps from a lazy, bounded stream."""
    if max_steps < 1 or batch_size < 1:
        raise ValueError("max_steps and batch_size must be positive")
    if learning_rate <= 0 or gradient_clip <= 0:
        raise ValueError("learning_rate and gradient_clip must be positive")

    target_device = torch.device(device)
    model.to(target_device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=0)
    total_loss = 0.0
    steps = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(target_device), targets.to(target_device)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(inputs, targets)
        if loss is None or not torch.isfinite(loss):
            raise RuntimeError("streaming training produced a missing or non-finite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()
        total_loss += float(loss.detach().cpu())
        steps += 1
        if steps >= max_steps:
            break

    if steps == 0:
        raise ValueError(
            "stream produced no complete token windows; increase data limits or reduce block_size"
        )
    if checkpoint_path is not None:
        save_checkpoint(
            checkpoint_path, model, optimizer=optimizer, epoch=1, step=steps
        )
    return {"steps": steps, "mean_batch_loss": total_loss / steps}
