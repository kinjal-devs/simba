# Build the minimum-viable SIMBA model

SIMBA already contains the tokenizer, decoder-only Transformer, training loop, checkpoint format and native `.simba` exporter. This workflow connects them into one repeatable bootstrap command. It creates an actual trainable model artifact; it does not claim general-purpose language competence.

## One-command bootstrap

Install the project and its free local training dependency:

```sh
python -m pip install -e ".[train]"
```

Put legally usable UTF-8 text in a local directory (TXT, JSON or JSONL), then run:

```sh
python -m simba_core.training.bootstrap data/seed --output-dir artifacts/simba-mvp --epochs 20
```

The command creates:

- `tokenizer.json`: byte-level BPE tokenizer trained only on the training split.
- `model.pt`: PyTorch model weights and resumable training state.
- `model.simba`: portable artifact for the standalone native inference engine.
- `dataset-manifest.json`: split counts and a reproducible corpus fingerprint.
- `test-evaluation.json`: held-out test metrics when a sufficiently large test split exists.

The default model is deliberately small and CPU-compatible. Reduce `--block-size`, `--d-model`, `--layers`, `--heads` or `--batch-size` if memory is constrained. Increase model size and training duration only after the small pipeline passes.

## Run the artifact

After building the native runtime:

```sh
./build/simba-generate artifacts/simba-mvp/model.simba "SIMBA is" 40
```

## Training-first acceptance

A successful bootstrap proves that a real parameterized Transformer was trained, its checkpoint can be loaded, the tokenizer vocabulary matches the model, and the native artifact was exported. It does not prove useful language quality. Next, run the held-out evaluation and generation benchmark, inspect the generated samples, record failures, and correct them in another training/test cycle.

Do not use the test split for tokenizer training, checkpoint selection or tuning. Keep the dataset source and usage rights documented. No paid API or hosted compute is required.
