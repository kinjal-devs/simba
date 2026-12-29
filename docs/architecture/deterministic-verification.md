# Deterministic evidence verification

## Purpose

The verification package is a local-first gate between model output and user-visible factual answers. The model proposes claims; Python code decides which claims are supported. The verifier uses only the Python standard library and does not call another model or a network service.

The verifier is deliberately conservative. It does **not** claim to solve unrestricted natural-language entailment. A model claim is accepted only when it matches a typed fact and its canonical statement in a trusted evidence record.

## Pipeline

1. Collect evidence records from an approved local source.
2. Use `build_candidate_prompt(question, evidence_blocks)` to produce the system and user messages for Qwen's JSON claim output.
3. Pass the raw JSON and the same evidence records to `verify_response`.
4. Display only the verifier's returned answer and status. Never display the model's raw answer as a verified fact.
5. Preserve rejected claims and reason codes for diagnostics.

No conversational worker/server exists in the current repository tree. This package is therefore standalone; it must be called by a future worker at its model-output boundary rather than being wired into the native C++ inference engine.

## Candidate JSON contract

The model output must contain these top-level fields:

```json
{
  "status": "KNOWN",
  "answer": "candidate answer; never trusted by the verifier",
  "claims": [
    {
      "text": "Qwen3-0.6B is SIMBA's first test model.",
      "fact_key": "model.first_test",
      "value": "Qwen3-0.6B",
      "evidence_ids": ["SIMBA-002"],
      "quote": "Qwen3-0.6B is SIMBA's first test model."
    }
  ]
}
```

The `fact_key` and typed `value` fields extend the original JSON proposal. They are required because substring quote matching alone cannot establish that a quotation supports a claim.

Allowed candidate statuses are `KNOWN`, `UNKNOWN`, and `CONFLICTING`. These are schema values only: the verifier does not trust the model's selected status or answer.

Each claim must be atomic and must include:
- `text`: exact canonical statement from a fact record (whitespace and case are normalized for comparison).
- `fact_key`: stable identifier for the fact, such as `project.name` or `deployment.public`.
- `value`: JSON scalar whose type and value must match the evidence fact.
- `evidence_ids`: one or more IDs from the supplied evidence records.
- `quote`: exact substring of at least six characters from a cited record's text.

## Evidence record contract

```json
{
  "id": "SIMBA-002",
  "text": "Qwen3-0.6B is SIMBA's first test model.",
  "source": "approved_project_facts",
  "trust": "APPROVED",
  "observed_at": "2026-12-29T10:00:00Z",
  "expires_at": null,
  "superseded_by": null,
  "facts": [
    {
      "key": "model.first_test",
      "value": "Qwen3-0.6B",
      "statement": "Qwen3-0.6B is SIMBA's first test model."
    }
  ]
}
```

Required record fields are `id`, `text`, `source`, `trust`, `observed_at`, and `facts`. Each fact requires `key`, `value`, and `statement`. Values must be JSON scalars; booleans and numbers are type-sensitive (`true` is not integer `1`).

Trust levels:
- `APPROVED`, `DOCUMENTED`, `OBSERVED`: trusted by default.
- `EXTERNAL`: not trusted by default; the caller must explicitly opt in through `trusted_levels` after evaluating the source.
- `UNVERIFIED`: never trusted by default.

Records with a future `observed_at`, an `expires_at` at or before the verification time, or a non-empty `superseded_by` are not active. Invalid evidence structures fail closed. Conflicting active trusted values for a fact key referenced by the candidate return `CONFLICTING`.

Missing facts mean unknown. Do not encode “not known” as a positive or negative fact about the real-world state. For example, absence of a `deployment.public` fact does not establish either deployment or non-deployment.

## Verification outcomes

- `KNOWN`: every candidate claim matches a trusted, current evidence fact, exact quote and canonical statement.
- `UNKNOWN`: no supported claim can be returned, evidence is absent/untrusted/stale, or input fails validation.
- `CONFLICTING`: trusted current evidence records disagree on a fact key used by a candidate claim.
- `PARTIALLY_VERIFIED`: at least one claim is supported and at least one is rejected. Only verified claims appear in the returned answer.

The model's free-form `answer` is never copied into the final answer. The verifier constructs the answer from canonical verified statements. The caller should render `verified_claims` and `rejected_claims` explicitly when the status is partial.

## Usage

Build the model messages with the standard-library prompt helper:

```python
from simba_core.verification import build_candidate_prompt

messages = build_candidate_prompt("What is SIMBA's first test model?", evidence_blocks)
# Send messages["system"] and messages["user"] to the local model adapter.
```

Then verify the raw model output:

```python
import json
from simba_core.verification import verify_response

raw_model_output = json.dumps({
    "status": "KNOWN",
    "answer": "Qwen3-0.6B is SIMBA's first test model.",
    "claims": [{
        "text": "Qwen3-0.6B is SIMBA's first test model.",
        "fact_key": "model.first_test",
        "value": "Qwen3-0.6B",
        "evidence_ids": ["SIMBA-002"],
        "quote": "Qwen3-0.6B is SIMBA's first test model."
    }]
})

result = verify_response(raw_model_output, evidence_blocks)
if result["final_status"] == "KNOWN":
    print(result["answer"])
else:
    print(result["final_status"], result["reason"])
```

## Security and correctness boundaries

- Invalid JSON, duplicate JSON keys, malformed schemas, fabricated IDs, untrusted sources, expired records and unsupported claims fail closed.
- A real quote alone is not proof. The quote, typed fact key/value and canonical statement must match within the same cited evidence record.
- Conflicting evidence is not silently resolved by the model.
- This verifier checks a structured fact registry; it is not a general semantic entailment engine and cannot prove arbitrary prose correct.
- Evidence ingestion remains a trust boundary. A false record marked `APPROVED` can still cause a false answer. Source authorization and record creation must be controlled separately.
- The verifier does not fetch or refresh external facts. Offline operation is supported, but offline data can become stale unless evidence is versioned, expired or superseded.
- A second generation from the same model is not proof and cannot override a failed deterministic check.

## Tests

Run:

```sh
python -m pytest -q tests/test_verification.py
ruff check simba_core/verification tests/test_verification.py
```

The initial 16-case smoke suite covers missing evidence, supported facts, fabricated IDs/quotes, unsupported claims, contradictions, freshness and malformed output. Additional edge tests cover duplicate JSON keys and partial verification.
