# SIMBA English language-learning corpus

This stage combines two useful ideas without replacing SIMBA's model:

- **TinyStories:** use a clean, story-shaped English corpus to teach a small model
  sentence formation, local coherence, and simple narrative progression.
- **MiniMind-style training discipline:** keep the data pipeline reproducible,
  train the tokenizer on the training split only, use a held-out validation/test
  split, then perform instruction fine-tuning as a separate stage. SIMBA already
  has deterministic splitting, train-only BPE, checkpoint resume, cosine learning
  rate decay, held-out evaluation, and response-masked instruction fine-tuning.

## Prepare data

Obtain a TinyStories-compatible JSON/JSONL dataset separately and review its
license and source before use. This command does not download anything, call an
API, or require a key. It accepts records with either a `text` or `story`
string field and emits SIMBA's standard `{"text": "..."}` JSONL format.

```sh
simba-language-prepare ./data/raw/tinystories \
  --output ./data/processed/tinystories.jsonl
```

The preparation pass normalizes Unicode/spacing, applies conservative length
and letter-ratio checks, removes exact duplicates, and prints an audit report.
It does not claim to detect factual errors, grammar errors, near-duplicates, or
copyright/license problems. Review the dataset license and sample the output.

## Train without evaluation leakage

```sh
simba-tokenize-data ./data/processed/tinystories.jsonl \
  --tokenizer-output ./artifacts/tinystories-tokenizer.json \
  --vocab-size 2048 --block-size 128 --stride 64 --batch-size 2

simba-train ./data/processed/tinystories.jsonl \
  --tokenizer ./artifacts/tinystories-tokenizer.json \
  --output ./artifacts/simba-tinystories.pt \
  --epochs 3 --block-size 128 --batch-size 2 \
  --d-model 64 --layers 2 --heads 4 --device cpu
```

The tokenizer and training commands independently make the same deterministic
document split. Keep the test split untouched until final evaluation. Start
with a short CPU smoke run; increase context/model size only after measuring
memory and time. A larger context is not automatically better and needs enough
training text to fill its windows.

## Next stage: instruction behavior

After pretraining, create a separate JSONL file with `instruction` and
`response` fields and run `simba-finetune`. Responses must fit the model's
context window. Do not train on the held-out test set.

## Acceptance

A successful data-preparation or training command proves only that the pipeline
runs. English quality needs a held-out prompt suite scored for grammar,
completeness, consistency, repetition, and relevance, plus human review. Tiny
story fluency does not establish broad factual knowledge or general reasoning.


## Fixed-prompt generation evaluation

Create a small JSONL prompt suite and keep it unchanged between checkpoint
comparisons:

```json
{"prompt":"Write a short story about a lost kite.","category":"story"}
{"prompt":"Explain how a seed grows into a plant.","category":"explanation"}
{"prompt":"Describe a rainy morning in three sentences.","category":"description"}
```

Run the same suite against each checkpoint:

```sh
simba-language-evaluate ./artifacts/simba-tinystories.pt ./data/eval/prompts.jsonl \
  --tokenizer ./artifacts/tinystories-tokenizer.json \
  --max-new-tokens 64 \
  --report ./artifacts/language-generation-report.json
```

The report stores each generated answer plus transparent surface diagnostics:
empty-output rate, exact prompt-copy rate, mean word count, distinct-2, and
repeated-trigram ratio. These are warning signals only. They do not grade
grammar, relevance, factual accuracy, or coherence. Manually compare the same
prompts across checkpoints and record human ratings separately.
