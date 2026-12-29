# M7 — Dataset quality, benchmarking and release workflow

M7 adds a measurable quality loop around the M6 training pipeline. It does not promise that a small locally trained model becomes a capable assistant: the included seed corpus is a pipeline fixture, not a sufficient pretraining corpus.

## 1. Audit a corpus

Use multiple independently authored documents. Keep validation for model selection and test for final reporting.

```sh
python -m simba_core.training.quality_cli data/corpus --validation-fraction 0.1 --test-fraction 0.1 --output artifacts/quality-audit.json
```

Add `--tokenizer artifacts/tokenizer.json` to report tokenization efficiency and round-trip checks. The report includes corpus size, lexical diversity, short/empty-quality indicators, duplicate counts, split overlap, byte fallback and warnings for missing held-out splits.

## 2. Build tokenizer and loaders

```sh
python -m simba_core.training.pipeline_cli data/corpus --tokenizer-output artifacts/tokenizer.json --vocab-size 512 --block-size 64 --batch-size 2 --validation-fraction 0.1 --test-fraction 0.1
```

The tokenizer is learned from training documents only. Windows do not cross split boundaries. Keep the tokenizer with the checkpoint that uses its vocabulary.

## 3. Train and evaluate

Use the M6 pretraining and checkpoint-resume workflow. Add `--best-checkpoint artifacts/best.pt` to save the checkpoint with the lowest validation loss; this requires a usable validation split. Run the held-out evaluation API on validation data during development and test data only for the final report. An empty validation or test split is a data-readiness failure, not a passing evaluation.

## 4. Run a generation benchmark

Create UTF-8 JSONL with one object per line:

```json
{"prompt":"What is a tokenizer?","reference":"A tokenizer maps text to token IDs."}
```

```sh
python -m simba_core.training.benchmark_cli artifacts/pretrain.pt data/benchmark.jsonl --tokenizer artifacts/tokenizer.json --max-new-tokens 48 --output artifacts/benchmark.json
```

The runner reports normalized exact match and word-token F1 per example. These are simple reference metrics, not a substitute for human review or broad capability/safety evaluation.

## 5. Track experiments

Append validation results and configurations to an experiment ledger:

```python
from simba_core.training.experiments import record_experiment, best_experiment
record_experiment("artifacts/experiments.jsonl", name="baseline", config={"seed": 42}, validation_report={"split": "validation", "loss": 2.1})
print(best_experiment("artifacts/experiments.jsonl"))
```

Model selection accepts validation loss only. Never choose a checkpoint using the test set.

## 6. Package a release candidate

```sh
python -m simba_core.training.release_cli artifacts/model.simba --tokenizer artifacts/tokenizer.json --evaluation artifacts/test-evaluation.json --output artifacts/simba-release.zip
```

The offline bundle contains the model, tokenizer, optional evaluation report, model card and SHA-256 manifest. A release candidate is a package, not a quality certification.

## Resource and licensing policy

All commands are local and use the existing Python/PyTorch stack plus the standard library. No paid API or hosted compute is required. Obtain corpus rights and respect licenses before training. Do not include private or personal data without appropriate permission and safeguards.
