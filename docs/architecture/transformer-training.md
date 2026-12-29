# SIMBA Transformer and Training

## Scope

M2 provides a small decoder-only next-token language model in PyTorch. It is a reference training implementation, not a claim that a useful general-purpose model has already been trained.

## Model

- Token embeddings; the M1 tokenizer vocabulary size is supplied through `ModelConfig.vocab_size`.
- Rotary positional embeddings (RoPE), generated from positions at runtime.
- RMSNorm before attention and feed-forward sublayers.
- Causal self-attention with grouped-query attention (GQA); set `n_kv_heads == n_heads` for ordinary multi-head attention.
- SwiGLU feed-forward network and residual connections.
- A vocabulary projection produces next-token logits. When targets are provided, the model computes cross-entropy loss.

The attention implementation uses a causal mask and intentionally favors a readable reference path over fused-kernel performance. The training path has no dependency on a paid service.

## Dataset, training and metrics

`TokenBlockDataset` turns one flat sequence of token IDs into fixed-length input/target windows. Each target is the input shifted by one token. The training loop uses AdamW, gradient clipping, deterministic seeding, optional validation loss, and checkpoint writes after each epoch.

A cosine-annealing learning-rate schedule decays from the configured learning rate toward `learning_rate * min_learning_rate_ratio` over the requested training steps. The default minimum ratio is `0.1`. The checkpoint stores optimizer and scheduler states so a resumed run can continue their state. Set the total epoch target on the initial run when planning a cosine schedule; extending a run after its original schedule has completed continues from its saved end-of-schedule learning rate.

Perplexity is reported as `exp(loss)` for both training and validation when validation data exists. It is a transformation of cross-entropy loss, not an independent quality guarantee. Validation metrics are omitted when the corpus split is too small to create a validation block.

The CLI reads UTF-8 `.txt` files, removes exact duplicates, applies the deterministic M1 document split, tokenizes each document and appends EOS between documents.

## Greedy reference generation

`generate_tokens` provides deterministic greedy decoding for correctness tests and small demonstrations. It accepts one non-empty prompt, repeatedly selects the highest-logit token, respects the configured context window, and can stop at an EOS token. It is a simple reference path without a KV cache or sampling controls.

## Run

Install the optional training dependencies:

```bash
python -m pip install -e ".[dev,train]"
```

Then train a small CPU model:

```bash
python -m simba_core.training.cli ./data/processed --tokenizer ./artifacts/simba_tokenizer.json --output ./artifacts/simba_checkpoint.pt --epochs 1 --block-size 64 --batch-size 2 --d-model 64 --layers 2 --heads 4 --device cpu
```

The corpus must contain at least `block_size + 1` training tokens. Tiny runs validate the pipeline only; they do not establish language quality. Model size, context length, batch size and runtime must be measured on the target hardware before attempting larger runs.

## Checkpoints

The versioned PyTorch checkpoint contains model configuration, model weights, epoch and step, plus optimizer and scheduler state when supplied. `load_checkpoint` validates the format/version and reconstructs the model. Checkpoints written before scheduler-state support remain loadable; resuming one starts a fresh learning-rate schedule. This checkpoint is a training artifact, not the future portable `.simba` inference format.

## Limitations

- No pretrained weights are included.
- No mixed-precision path is enabled yet.
- Greedy generation is intentionally simple and has no KV cache.
- No tokenizer/model binary exporter or native inference engine is included.
- CPU training speed depends heavily on hardware and corpus size.
