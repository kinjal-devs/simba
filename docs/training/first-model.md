# First trained SIMBA demonstration model

This is a **small pipeline demonstration**, not a general-purpose assistant. The included seed corpus is original, short educational text about language-model engineering. A model trained on it may repeat phrases and will have very limited knowledge.

The file `build/tiny.simba` is a random-weight test fixture. Do not use it to judge language quality.

## Train on Termux

Run from the repository root after installing the training extra:

```sh
python -m simba_core.tokenizer.cli data/seed --output artifacts/simba_tokenizer.json --vocab-size 512
python -m simba_core.training.cli data/seed --tokenizer artifacts/simba_tokenizer.json --output artifacts/simba_checkpoint.pt --epochs 20 --block-size 32 --batch-size 2 --d-model 32 --layers 1 --heads 2 --device cpu
python -m simba_core.export.binary artifacts/simba_checkpoint.pt --tokenizer artifacts/simba_tokenizer.json --output artifacts/simba-trained-demo.simba
```

The training run uses CPU and can take time on a phone. It needs the optional PyTorch dependency. It does not require a paid API or cloud service. If the phone reports memory pressure or the run is too slow, stop it and reduce the model settings or use fewer epochs.

## Run the trained model

With the native runtime already built:

```sh
./build/simba-generate artifacts/simba-trained-demo.simba "SIMBA is" 40
```

To use it in the browser, stop the currently running server with Ctrl+C, then start:

```sh
python -m simba_core.server --model artifacts/simba-trained-demo.simba --library build/libsimba.so --host 127.0.0.1 --port 8787
```

Open `http://127.0.0.1:8787` again. The browser will identify `tiny.simba` as a test model; a different model filename is displayed normally.

## What this does and does not prove

- It proves the tokenizer, training loop, checkpoint, exporter, native loader, and browser can be connected to a model that has undergone training.
- It does **not** prove broad language competence, factual reliability, or assistant-quality conversation.
- The small seed corpus is only a smoke-test dataset. For meaningful language quality, replace or extend it with a much larger, diverse, legally usable corpus and evaluate on held-out examples.
- Keep the tokenizer fixed after training. A tokenizer/model vocabulary mismatch invalidates the model artifact.
