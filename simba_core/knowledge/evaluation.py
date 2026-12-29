"""Source-level retrieval metrics for explicitly labelled local test queries."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from simba_core.knowledge.store import KnowledgeStore


def evaluate_retrieval(
    store: KnowledgeStore,
    cases: Sequence[Mapping[str, Any]],
    *,
    k: int = 5,
) -> dict[str, Any]:
    """Measure retrieval against caller-supplied relevant source IDs.

    Each case must contain a non-empty query and a non-empty
    relevant_source_ids sequence. Metrics are source-level: repeated chunks
    from one source count once. P@k uses k as its denominator, including
    unfilled result slots.
    """
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 50:
        raise ValueError("k must be an integer between 1 and 50")
    if not cases:
        raise ValueError("at least one labelled retrieval case is required")

    rows: list[dict[str, Any]] = []
    precision_total = recall_total = reciprocal_rank_total = hit_total = 0.0
    for index, case in enumerate(cases):
        query = case.get("query")
        relevant = case.get("relevant_source_ids")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"case {index}: query must be non-empty text")
        if (
            not isinstance(relevant, Sequence)
            or isinstance(relevant, (str, bytes))
            or not relevant
            or any(not isinstance(source, str) or not source.strip() for source in relevant)
        ):
            raise ValueError(f"case {index}: relevant_source_ids must be a non-empty sequence of source IDs")

        expected = set(relevant)
        results = store.search(query, limit=k)
        retrieved: list[str] = []
        for result in results:
            source_id = str(result["source_id"])
            if source_id not in retrieved:
                retrieved.append(source_id)
        hits = len(expected.intersection(retrieved))
        precision = hits / k
        recall = hits / len(expected)
        first_rank = next(
            (rank for rank, source_id in enumerate(retrieved, 1) if source_id in expected),
            None,
        )
        reciprocal_rank = 1.0 / first_rank if first_rank is not None else 0.0
        hit = float(hits > 0)
        precision_total += precision
        recall_total += recall
        reciprocal_rank_total += reciprocal_rank
        hit_total += hit
        rows.append({
            "index": index,
            "query": query,
            "relevant_source_ids": sorted(expected),
            "retrieved_source_ids": retrieved,
            "precision_at_k": precision,
            "recall_at_k": recall,
            "reciprocal_rank": reciprocal_rank,
            "hit": bool(hit),
        })

    count = len(rows)
    return {
        "format": "simba-retrieval-evaluation",
        "version": 1,
        "queries": count,
        "k": k,
        "mean_precision_at_k": precision_total / count,
        "mean_recall_at_k": recall_total / count,
        "mean_reciprocal_rank": reciprocal_rank_total / count,
        "hit_rate_at_k": hit_total / count,
        "results": rows,
        "judgement_source": "caller_supplied_relevant_source_ids",
    }
