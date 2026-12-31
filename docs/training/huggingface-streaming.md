# Hugging Face streaming pretraining

SIMBA can read a Hugging Face dataset lazily without downloading its complete
repository. The first configured source is `PleIAs/English-PD`.

## Install

Install the existing training dependencies and the optional Hub streaming extra:

```powershell
E:\simba-env\Scripts\python.exe -m pip install -e ".[train,stream]"
```

Run from the repository root:

```powershell
E:\simba-env\Scripts\simba-stream-train.exe --dataset PleIAs/English-PD --device cpu --max-steps 100
```

Or invoke the module directly:

```powershell
E:\simba-env\Scripts\python.exe -m simba_core.training.streaming_cli --device cpu --max-steps 100
```

## Memory and data controls

The stream path uses bounded limits rather than reading the full dataset:

- Tokenizer sample: at most 500 documents, 10,000 characters per document,
  and 250,000 characters total by default.
- Training stream: at most 10,000 documents, 50,000 characters per document,
  and 10 million characters total by default.
- Text is tokenized in 8,192-character chunks.
- Training examples are fixed-size token windows, with a bounded shuffle buffer.
- The run stops after the configured optimizer-step limit.
- Validation records are reserved from the front of the same deterministic
  shuffled stream and evaluated separately.

These limits are configurable in the CLI. Increasing them increases network
traffic, processing time, and memory use. Streaming avoids downloading the
entire 362 GB repository; it does not mean zero data transfer or zero caching.
The Hugging Face client may maintain small metadata/cache files.

## Reproducibility and caveats

The tokenizer is trained only on the bounded training sample, not on validation
records. The tokenizer JSON and model checkpoint are separate output artifacts.
Keep them together: their vocabulary sizes must match.

The dataset publisher describes English-PD as public domain worldwide, but
also documents OCR transcription errors and formatting artefacts. Review the
dataset card and provenance before redistributing derived datasets or model
artifacts:

- https://huggingface.co/datasets/PleIAs/English-PD

This feature is an experimental CPU training path, not a claim that a small
number of steps produces fluent English. Use held-out validation loss and
independent generation tests before making language-quality claims.

The existing local-file tokenizer and training commands remain available.
