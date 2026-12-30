# SIMBA native weekend training

This runner trains SIMBA's **native** Transformer. It does not call an external
LLM or change the provider track.

## Compatibility contract

The runner uses the repository's existing \`SIMBATransformer\` (RMSNorm, RoPE,
GQA and SwiGLU), byte-level BPE tokenizer, checkpoint format and \`.simba\`
exporter. Do not substitute a separate Transformer implementation or a
byte-only fallback tokenizer. The tokenizer vocabulary must match the model.

## Install

\`\`\`sh
python -m pip install -e ".[dev,train]"
\`\`\`

The optional training extra includes Hugging Face \`datasets\`. A CUDA T4 is
used automatically when PyTorch reports CUDA availability; otherwise the
runner uses CPU. GPU availability, queue time and session limits are not
guaranteed by Kaggle or Colab.

## Run a bounded baseline

Use a tokenizer already trained and saved by SIMBA. Keep the tokenizer file
with the resulting checkpoint.

\`\`\`sh
simba-weekend --tokenizer artifacts/tokenizer.json --work-dir simba_weekend
\`\`\`

Default configuration: 6 layers, width 384, 6 attention heads, context 256,
batch 32, gradient accumulation 2, FP16 autocast/GradScaler on CUDA, and
2,500 optimizer steps. The runner streams the TinyStories train and validation
splits, takes bounded story counts, and caches packed token blocks under
\`work-dir/data/\`.

For a smaller smoke run:

\`\`\`sh
simba-weekend --tokenizer artifacts/tokenizer.json --work-dir simba_smoke --train-stories 2000 --validation-stories 200 --layers 2 --width 128 --heads 4 --block-size 128 --batch-size 4 --gradient-accumulation 1 --max-steps 20 --save-every 10 --eval-every 10
\`\`\`

## Resume

Checkpoints are written at the configured interval. Resume to an absolute
target step; for example, after a 1,500-step chunk:

\`\`\`sh
simba-weekend --tokenizer artifacts/tokenizer.json --work-dir simba_weekend --max-steps 2500 --resume
\`\`\`

The runner checks model configuration and a fingerprint of the cached token
streams before resuming. It restores optimizer and AMP scaler state. Preserve
the entire work directory, including cached data and tokenizer.

## Native export and C++ parity

The runner exports \`simba_weekend/simba-trained.simba\` and writes a PyTorch
reference fixture. To perform an actual C++ comparison, supply the built
\`simba-logits\` executable:

\`\`\`sh
simba-weekend --tokenizer artifacts/tokenizer.json --work-dir simba_weekend --resume --cpp-logits build/simba-logits
\`\`\`

The C++ comparison uses the exact prompt token IDs and checks the maximum
absolute difference against the configured tolerance (default 2e-4). Without
\`--cpp-logits\`, parity is explicitly reported as \`not_run\`; export alone is
not a parity pass.

## Reports and SFT

Outputs are intentionally separate:

- \`eval/native_report.json\`: native checkpoint, validation loss/perplexity,
  architecture, device, and generation samples.
- \`eval/external_report.json\`: explicitly says no external evaluation was run
  by this native-training command.
- \`parity/parity_report.json\`: actual C++ comparison status or \`not_run\`.

Instruction fine-tuning remains a separate, existing workflow:

\`\`\`sh
simba-finetune simba_weekend/checkpoints/best.pt data/instructions.jsonl --tokenizer simba_weekend/tokenizer.json --output simba_weekend/checkpoints/instruct.pt --device cuda
\`\`\`

Only run SFT with a suitable, licensed JSONL instruction dataset and after
reviewing base-model samples. A smoke run is not proof of general instruction
following.

## Acceptance and honest status

A checkpoint is a verified training artifact only after it reloads with the
matching tokenizer/configuration and its metadata/hash are recorded. C++ parity
is PASS only when the C++ executable comparison ran and met tolerance. A lower
validation loss and readable samples are baseline evidence, not proof of
factual knowledge, reasoning, alignment, broad language competence or
multimodality. Those capabilities remain deferred until independently tested.

The 48-hour schedule is a target, not a guarantee. Stop or resume from a saved
checkpoint if a free GPU queue, quota, session timeout or memory limit prevents
completion. Do not invent run results or update acceptance status without
the generated artifacts and logs.
