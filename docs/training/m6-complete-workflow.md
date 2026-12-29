# M6.3-M6.7 complete training workflow

This guide connects M6.1 corpus preparation and M6.2 tokenizer/data-loader integration with pretraining, resumable checkpoints, held-out evaluation, supervised instruction tuning, and native export.

## 1. Prepare a corpus

Use multiple independently authored local TXT, JSON, or JSONL documents so deterministic document-level splitting can produce train, validation, and test sets. Keep the same split fractions in tokenization and training:

```sh
simba-prepare-data data/corpus --manifest artifacts/dataset-manifest.json --validation-fraction 0.1 --test-fraction 0.1
simba-tokenize-data data/corpus --tokenizer-output artifacts/tokenizer.json --vocab-size 512 --block-size 64 --batch-size 2 --validation-fraction 0.1 --test-fraction 0.1
```

The corpus split is deterministic by normalized document content hash. BPE is trained only on training documents. The training CLI independently recreates the same split and records a dataset fingerprint in its manifest and checkpoint; resume rejects a changed fingerprint.

## 2. Pretrain

```sh
simba-train data/corpus --tokenizer artifacts/tokenizer.json --dataset-manifest artifacts/dataset-manifest.json --output artifacts/pretrain.pt --epochs 1 --block-size 64 --batch-size 2 --d-model 32 --layers 1 --heads 2 --validation-fraction 0.1 --test-fraction 0.1 --device cpu
```

The trainer uses the M6 deterministic corpus pipeline, AdamW, gradient clipping, cosine learning-rate decay, validation-loss reporting, and checkpoint save/resume. The test split is constructed for later evaluation but is never passed to the training loop. Resume with --resume-from artifacts/pretrain.pt and set --epochs to the desired total epoch count.

## 3. Evaluate held-out data

Use validation for development decisions and keep test untouched until final evaluation. The evaluation API reports token-weighted loss, perplexity, token count, and batch count. Empty splits return null metrics and must not be treated as successful quality evidence.

```python
from simba_core.training.corpus import load_documents, split_documents
from simba_core.training.pipeline import build_tokenized_splits
from simba_core.tokenizer import Tokenizer
from simba_core.training.m6 import evaluate_checkpoint, write_evaluation_report

documents, blank_count = load_documents(["data/corpus"])
splits = split_documents(
    documents, validation_fraction=0.1, test_fraction=0.1,
    blank_records_removed=blank_count,
)
tokenizer = Tokenizer.load("artifacts/tokenizer.json")
tokenized = build_tokenized_splits(splits, tokenizer, block_size=64)
if tokenized.test_dataset is None:
    raise RuntimeError("test split is too small for held-out evaluation")
report = evaluate_checkpoint("artifacts/pretrain.pt", tokenized.test_dataset)
write_evaluation_report(report, "artifacts/test-evaluation.json")
```

Do not use test results to choose training settings or checkpoints. Use validation loss for model selection.

## 4. Instruction fine-tuning

Create a UTF-8 JSONL file with one object per line:

```json
{"instruction":"Explain a tokenizer.","response":"A tokenizer converts text into token IDs."}
```

Use InstructionDataset.from_jsonl(path, tokenizer, block_size) and pass the dataset to train_model with a model loaded from a compatible checkpoint. Prompt positions are masked with -100; response tokens and EOS are supervised. Responses that do not fit the context are rejected rather than silently truncated.

## 5. Export and native acceptance

```sh
python -m simba_core.export.binary artifacts/pretrain.pt --tokenizer artifacts/tokenizer.json --output artifacts/simba-trained.simba
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
```

The existing CI Python/C++ parity job validates the native engine against the Python reference. Passing engineering checks does not imply general language competence.

## Resource guidance

Start with one epoch, context 64, batch size 2, width 32, one layer, and CPU. Training time and memory grow with context, width, layers, batch size, and corpus size. Stop if the phone becomes unstable. No paid service or API is required.
