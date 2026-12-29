"""Fail-closed verification for structured, evidence-backed model claims.

This module uses only the Python standard library. It does not attempt to infer
natural-language entailment: a claim must match a typed fact and its canonical
statement in a trusted evidence record.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

_ALLOWED_CANDIDATE_STATUSES = {"KNOWN", "UNKNOWN", "CONFLICTING"}
_DEFAULT_TRUSTED_LEVELS = frozenset({"APPROVED", "DOCUMENTED", "OBSERVED"})
_ALLOWED_TRUST_LEVELS = _DEFAULT_TRUSTED_LEVELS | {"EXTERNAL", "UNVERIFIED"}
_SCALAR_TYPES = (str, int, float, bool, type(None))


def _result(
    status: str,
    answer: str = "UNKNOWN",
    *,
    reason: str,
    verified_claims: list[dict[str, Any]] | None = None,
    rejected_claims: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "final_status": status,
        "answer": answer,
        "reason": reason,
        "verified_claims": verified_claims or [],
        "rejected_claims": rejected_claims or [],
    }


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def _is_json_scalar(value: Any) -> bool:
    return type(value) in _SCALAR_TYPES and not (
        type(value) is float and not math.isfinite(value)
    )


def _same_value(left: Any, right: Any) -> bool:
    """Compare JSON scalar values without treating bool as int."""
    return type(left) is type(right) and left == right


def _normalise_statement(value: str) -> str:
    return " ".join(value.split()).casefold()


def _load_evidence(
    evidence_blocks: Sequence[Mapping[str, Any]],
    *,
    now: datetime,
    trusted_levels: frozenset[str],
) -> tuple[dict[str, Mapping[str, Any]], str | None]:
    evidence_by_id: dict[str, Mapping[str, Any]] = {}
    for block in evidence_blocks:
        if not isinstance(block, Mapping):
            return {}, "INVALID_EVIDENCE_RECORD"
        evidence_id = block.get("id")
        text = block.get("text")
        source = block.get("source")
        trust = block.get("trust")
        observed_at = _parse_time(block.get("observed_at"))
        facts = block.get("facts")
        if (
            not isinstance(evidence_id, str)
            or not evidence_id.strip()
            or not isinstance(text, str)
            or not isinstance(source, str)
            or not isinstance(trust, str)
            or trust not in _ALLOWED_TRUST_LEVELS
            or observed_at is None
            or not isinstance(facts, list)
        ):
            return {}, "INVALID_EVIDENCE_RECORD"
        if evidence_id in evidence_by_id:
            return {}, "DUPLICATE_EVIDENCE_ID"
        for fact in facts:
            if (
                not isinstance(fact, Mapping)
                or not isinstance(fact.get("key"), str)
                or not fact.get("key")
                or not _is_json_scalar(fact.get("value"))
                or not isinstance(fact.get("statement"), str)
                or not fact.get("statement").strip()
            ):
                return {}, "INVALID_EVIDENCE_FACT"
        evidence_by_id[evidence_id] = block

    active: dict[str, Mapping[str, Any]] = {}
    for evidence_id, block in evidence_by_id.items():
        if block.get("trust") not in trusted_levels:
            continue
        observed_at = _parse_time(block.get("observed_at"))
        if observed_at is None or observed_at > now:
            continue
        if block.get("superseded_by"):
            continue
        expires_at_value = block.get("expires_at")
        if expires_at_value is not None:
            expires_at = _parse_time(expires_at_value)
            if expires_at is None:
                return {}, "INVALID_EVIDENCE_EXPIRY"
            if expires_at <= now:
                continue
        active[evidence_id] = block
    return active, None


def verify_response(
    raw_model_output: str,
    evidence_blocks: Sequence[Mapping[str, Any]],
    *,
    now: datetime | None = None,
    trusted_levels: frozenset[str] = _DEFAULT_TRUSTED_LEVELS,
) -> dict[str, Any]:
    """Verify a model's JSON claims against trusted, current evidence.

    Candidate status and answer are never trusted. A claim is accepted only if:
    its evidence IDs exist and are trusted/current; its exact quote occurs in a
    cited block; and its typed fact key, value, and canonical statement all
    match a fact recorded in that same block.

    Unknown, malformed, unsupported, or ambiguous output fails closed.
    """
    if not isinstance(raw_model_output, str):
        return _result("UNKNOWN", reason="INVALID_JSON")
    try:
        candidate = json.loads(
            raw_model_output,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_json_constant,
        )
    except (json.JSONDecodeError, TypeError, ValueError):
        return _result("UNKNOWN", reason="INVALID_JSON")
    if not isinstance(candidate, dict):
        return _result("UNKNOWN", reason="INVALID_SCHEMA")
    if (
        not isinstance(candidate.get("status"), str)
        or candidate.get("status") not in _ALLOWED_CANDIDATE_STATUSES
        or not isinstance(candidate.get("answer"), str)
        or not isinstance(candidate.get("claims"), list)
    ):
        return _result("UNKNOWN", reason="INVALID_SCHEMA")

    if not evidence_blocks:
        reason = (
            "VERIFIED_ABSTENTION"
            if candidate["status"] == "UNKNOWN" and not candidate["claims"]
            else "BLOCKED_NO_EVIDENCE_SUPPLIED"
        )
        return _result("UNKNOWN", reason=reason)

    current_time = now or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)
    active_evidence, evidence_error = _load_evidence(
        evidence_blocks,
        now=current_time,
        trusted_levels=frozenset(trusted_levels),
    )
    if evidence_error:
        return _result("UNKNOWN", reason=evidence_error)
    if not active_evidence:
        return _result("UNKNOWN", reason="NO_TRUSTED_CURRENT_EVIDENCE")

    claims = candidate["claims"]
    if not claims:
        return _result("UNKNOWN", reason="NO_VERIFIABLE_CLAIMS")

    claim_keys: set[str] = set()
    for claim in claims:
        if not isinstance(claim, dict):
            return _result("UNKNOWN", reason="INVALID_CLAIM_SCHEMA")
        if (
            not isinstance(claim.get("text"), str)
            or not isinstance(claim.get("fact_key"), str)
            or not claim.get("fact_key")
            or not _is_json_scalar(claim.get("value"))
            or not isinstance(claim.get("evidence_ids"), list)
            or not claim["evidence_ids"]
            or any(not isinstance(item, str) for item in claim["evidence_ids"])
            or not isinstance(claim.get("quote"), str)
        ):
            return _result("UNKNOWN", reason="INVALID_CLAIM_SCHEMA")
        claim_keys.add(claim["fact_key"])

    values_by_key: dict[str, list[Any]] = {key: [] for key in claim_keys}
    for block in active_evidence.values():
        for fact in block["facts"]:
            key = fact["key"]
            if key in values_by_key and not any(
                _same_value(fact["value"], value) for value in values_by_key[key]
            ):
                values_by_key[key].append(fact["value"])
    if any(len(values) > 1 for values in values_by_key.values()):
        return _result("CONFLICTING", reason="CONFLICTING_TRUSTED_EVIDENCE")

    verified: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for claim in claims:
        evidence_ids = claim["evidence_ids"]
        quote = claim["quote"]
        if len(quote.strip()) < 6:
            rejected.append({**claim, "reason": "QUOTE_TOO_SHORT"})
            continue
        if any(evidence_id not in active_evidence for evidence_id in evidence_ids):
            rejected.append({**claim, "reason": "UNKNOWN_OR_UNTRUSTED_EVIDENCE_ID"})
            continue

        supporting_ids: list[str] = []
        for evidence_id in evidence_ids:
            block = active_evidence[evidence_id]
            if quote not in block["text"]:
                continue
            for fact in block["facts"]:
                if (
                    fact["key"] == claim["fact_key"]
                    and _same_value(fact["value"], claim["value"])
                    and _normalise_statement(fact["statement"])
                    == _normalise_statement(claim["text"])
                ):
                    supporting_ids.append(evidence_id)
                    break

        if not supporting_ids:
            rejected.append({**claim, "reason": "CLAIM_NOT_GROUNDED"})
            continue
        verified.append({
            "text": claim["text"],
            "fact_key": claim["fact_key"],
            "value": claim["value"],
            "evidence_ids": supporting_ids,
            "quote": quote,
        })

    if rejected and verified:
        return _result(
            "PARTIALLY_VERIFIED",
            " ".join(item["text"] for item in verified),
            reason="SOME_CLAIMS_REJECTED",
            verified_claims=verified,
            rejected_claims=rejected,
        )
    if rejected or not verified:
        return _result(
            "UNKNOWN",
            reason="FAILED_GROUNDING_CHECK",
            rejected_claims=rejected,
        )

    # Construct the answer from canonical, verified statements—not model prose.
    return _result(
        "KNOWN",
        " ".join(item["text"] for item in verified),
        reason="ALL_CLAIMS_VERIFIED",
        verified_claims=verified,
    )
