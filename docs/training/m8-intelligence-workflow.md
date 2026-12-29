# M8 — Intelligence and capability evidence workflow

M8 adds a conservative corpus filter and generation diagnostics around the existing M6/M7 training and benchmark workflows. It does not claim that passing diagnostics makes a model intelligent or safe.

## 1. Filter corpus records

Use the existing corpus preparation flow to load local TXT, JSON and JSONL records, then apply the M8 hygiene filter:

```python
from simba_core.training.corpus import load_documents
from simba_core.training.corpus_quality import filter_documents

documents, blank_count = load_documents(["data/corpus"])
result = filter_documents(
    documents,
    min_characters=40,
    max_characters=200_000,
)
print(result.report)
for rejected in result.rejected:
    print(rejected)
```

The filter rejects short or oversized records, Unicode replacement characters and unexpected control characters. It does not rewrite accepted text. It is not a PII, copyright, factuality or safety detector. Keep source permissions and provenance records separately.

## 2. Train with M6/M7

Use the established tokenizer, split, pretraining, checkpoint-resume and fine-tuning commands documented in `m6-complete-workflow.md` and `m7-quality-workflow.md`. Keep validation data for development/model selection and test data for final reporting. Do not report a test score when the test split is empty.

## 3. Benchmark generation

Prepare UTF-8 JSONL with independent prompts and reference answers:

```json
{"prompt":"What does a tokenizer do?","reference":"A tokenizer converts text into token IDs."}
{"prompt":"What is a training checkpoint?","reference":"A saved model and training state used to resume or evaluate training."}
```

Run the existing benchmark:

```sh
python -m simba_core.training.benchmark_cli build/model.pt data/benchmark.jsonl --tokenizer build/tokenizer.json --max-new-tokens 48 --output build/m8-benchmark.json
```

## 4. Diagnose generated output

```sh
python -m simba_core.training.intelligence_cli build/m8-benchmark.json --output build/m8-diagnostics.json
```

The diagnostics report measures empty outputs, replacement characters, repeated-token ratio, exact match and token F1, with optional per-task summaries when benchmark rows contain a `task` field. Thresholds can be configured:

```sh
python -m simba_core.training.intelligence_cli build/m8-benchmark.json --max-empty-fraction 0.05 --max-repetition-ratio 0.70
```

The CLI returns exit code 1 when configured diagnostic checks fail and 2 for malformed input or I/O errors. A pass means only that those checks passed; reference overlap is not a reliable measure of factuality or reasoning.

## 5. Compare experiments

Use the API to compare two benchmark reports on the same metric:

```python
from simba_core.training.intelligence import compare_benchmark_reports

comparison = compare_benchmark_reports(
    baseline_report,
    candidate_report,
    metric="mean_token_f1",
)
print(comparison)
```

Compare models on the same prompts, references, decoding settings and tokenizer-compatible evaluation setup. Keep the test set out of checkpoint selection.

## 6. M8 acceptance

- Corpus filtering is deterministic and emits rejection reasons.
- Benchmark diagnostics reject malformed reports and expose output pathologies.
- Baseline/candidate comparison reports an explicit metric delta.
- Python tests, Ruff, native build and CTest pass.
- A meaningful capability claim requires a sufficiently large, independently sourced held-out evaluation set and review of individual outputs.

## Resource policy

The M8 additions use the existing local Python stack and standard library. No paid APIs, hosted inference or cloud compute are required. On low-memory devices, use small batches and short generation limits.

## 3a. Memory-conscious gradient accumulation and early stopping

For constrained devices, the M8 optimization utilities provide token-weighted micro-batch accumulation and resumable early-stopping state:

```python
from simba_core.training.optimization import EarlyStopping, seed_everything, train_accumulated_epoch

seed_everything(42)
stopper = EarlyStopping(patience=3, min_delta=0.001)
report = train_accumulated_epoch(
    model,
    train_loader,
    optimizer,
    accumulation_steps=4,
    gradient_clip=1.0,
)
if validation_loss is not None and stopper.update(validation_loss):
    print("early stopping criterion reached")
```

Use the same seed, dataset fingerprint, tokenizer and configuration when comparing runs. Save `stopper.state_dict()` in experiment metadata/checkpoints if the early-stopping decision must resume exactly. Gradient accumulation reduces per-step batch memory but does not reduce the model's parameter or optimizer-state memory.


## 7. Dataset leakage and tokenizer coverage audit

Prepare separate training and held-out evaluation folders. Run:

```sh
python -m simba_core.training.capability_cli \
  --training-corpus data/train \
  --evaluation-corpus data/test \
  --tokenizer build/simba-m6-tokenizer.json \
  --output build/m8-capability-audit.json
```

The audit reports exact normalized duplicates and shared word n-grams, plus UTF-8 bytes per token and exact tokenizer round-trip coverage. Lexical overlap is a warning signal, not proof of contamination; semantic paraphrases are not detected. Keep test data out of training and checkpoint selection.

Add a `task` field to benchmark JSONL records to obtain separate summaries:

```json
{"task":"reasoning","prompt":"...","reference":"..."}
{"task":"mathematics","prompt":"...","reference":"..."}
{"task":"coding","prompt":"...","reference":"..."}
{"task":"language","prompt":"...","reference":"..."}
```

Pass the benchmark report with `--benchmark-report` to the capability audit CLI. Use independently authored or appropriately licensed held-out examples. The scores remain reference-overlap metrics, not proof of reasoning or correctness.

## 8. Integrated memory-conscious training

The main `train_model` path now accepts gradient accumulation and early stopping, so pretraining and fine-tuning callers using this shared loop receive the same behavior:

```sh
python -m simba_core.training.cli data/seed \
  --tokenizer build/simba-m6-tokenizer.json \
  --gradient-accumulation-steps 4 \
  --early-stopping-patience 3 \
  --early-stopping-min-delta 0.001
```

Gradient accumulation reduces micro-batch memory pressure. Early stopping requires a non-empty validation dataset and is disabled by default. For a resumable early-stopping decision, preserve its state separately; the current checkpoint format does not persist the stopper state.

## 9. Native inference performance smoke benchmark

After building the native runtime, run:

```sh
python -m simba_core.training.native_benchmark_cli \
  build/simba-generate build/m6-verification/simba-trained.simba \
  "SIMBA is" --max-new-tokens 32 --repeats 3 \
  --output build/m8-native-benchmark.json
```

This records process-level latency and basic output-health signals. Latency includes process startup and is not a portable tokens-per-second score. Review generated text manually and compare runs on the same device and artifact.


The Transformer attention block also uses PyTorch scaled-dot-product attention with a causal mask, allowing PyTorch to select an optimized CPU/GPU kernel while preserving autoregressive masking. The implementation remains compatible with the existing model parameter layout and native export format.

For instruction fine-tuning, keep a separate JSONL validation file and pass `--validation-instructions` when enabling early stopping:

```sh
python -m simba_core.training.finetune_cli build/pretrain.pt data/instructions-train.jsonl \
  --validation-instructions data/instructions-validation.jsonl \
  --tokenizer build/simba-m6-tokenizer.json \
  --gradient-accumulation-steps 4 \
  --early-stopping-patience 3
```
