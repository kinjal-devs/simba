# M6.2 — Tokenizer and data-loader integration

M6.2 connects M6.1's deterministic document splits to SIMBA's byte-level BPE and
next-token training datasets.

## Guarantees

- BPE merges are learned from **training documents only**. Validation and test
  text is not passed to the tokenizer trainer.
- Each split is encoded independently. No token window can cross from train to
  validation or test.
- BOS/EOS markers are added per document by default, preserving document
  boundaries in the concatenated language-model stream.
- The training dataset must contain at least `block_size + 1` tokens. Short
  validation/test splits are represented by `None` datasets, not treated as
  training failures.
- Training batches are shuffled with a seeded generator; validation and test
  batches preserve order. DataLoader workers default to zero for predictable,
  low-overhead local/Termux use.
- The saved tokenizer is the exact tokenizer whose IDs are used by the data
  pipeline and must be reused when constructing the model/exporting weights.

## One-command preparation

After installing the optional training dependencies:

```sh
python -m pip install -e ".[train]"
simba-tokenize-data data/corpus \
  --tokenizer-output artifacts/simba_tokenizer.json \
  --vocab-size 512 --block-size 64 --batch-size 2
```

The command reloads and deterministically splits the local TXT/JSON/JSONL
corpus, trains BPE only on the training split, builds token windows/loaders,
saves the tokenizer, and prints document/token/window/batch counts.

## Python API

```python
from simba_core.training import (
    build_data_loaders,
    build_tokenized_splits,
    load_documents,
    split_documents,
    train_tokenizer,
)

documents, blank_count = load_documents(["data/corpus"])
splits = split_documents(documents, blank_records_removed=blank_count)
tokenizer = train_tokenizer(splits.train, vocab_size=512)
tokenized = build_tokenized_splits(splits, tokenizer, block_size=64)
loaders = build_data_loaders(tokenized, batch_size=2, seed=42)
```

Use `tokenized.train_dataset` and `tokenized.validation_dataset` with the
existing `train_model` API. Keep `tokenized.test_dataset` separate for final
held-out evaluation; do not use it to tune training settings.

This stage validates pipeline correctness, not language-model quality. A
successful tokenization run does not mean the model has been trained.
