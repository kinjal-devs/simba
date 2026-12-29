# M6.3-M6.7 complete training workflow

This guide connects M6.1 corpus preparation and M6.2 tokenizer/data-loader integration with pretraining, resumable checkpoints, held-out evaluation, supervised instruction tuning, and native export.

## 1. Prepare a corpus
Use multiple local TXT, JSON, or JSONL documents so deterministic document-level splitting can produce held-out validation and test data.
```sh
simba-prepare-data data/corpus --manifest artifacts/dataset.json
simba-tokenize-data data/corpus --tokenizer-output artifacts/tokenizer.json --vocab-size 512 --block-size 64 --batch-size 2
```

## 2. Pretrain
```sh
python -m simba_core.training.cli data/corpus --tokenizer artifacts/tokenizer.json --output artifacts/pretrain.pt --epochs 1 --block-size 64 --batch-size 2 --d-model 32 --layers 1 --heads 2 --device cpu
```
The trainer uses AdamW, gradient clipping, cosine learning-rate decay, loss/perplexity reporting, and checkpoint save/resume. Resume with --resume-from artifacts/pretrain.pt and set --epochs to the desired total epoch count.

## 3. Evaluate held-out data
Use validation for development decisions and keep test untouched until final evaluation. The evaluation API reports token-weighted loss, perplexity, token count, and batch count. Empty splits return null metrics.
```python
from simba_core.training.m6 import evaluate_model, write_evaluation_report
report = evaluate_model(model, held_out_dataset, batch_size=2, device='cpu')
write_evaluation_report(report, 'artifacts/evaluation.json')
```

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