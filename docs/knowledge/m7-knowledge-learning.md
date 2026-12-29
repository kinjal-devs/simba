# M7 — Knowledge & Learning Engine

SIMBA's local knowledge layer stores source documents as deterministic text chunks in SQLite and retrieves relevant chunks using BM25 lexical ranking. It is CPU-friendly and uses only the Python standard library; no hosted vector database, embedding API, or network is required.

## Contract

- KnowledgeStore(database, namespace) creates a persistent, isolated namespace.
- add_document(source_id, text) replaces that source's prior chunks atomically.
- search(query, limit) returns ranked chunks with source IDs and stable citation labels (source#chunk-N).
- delete_document and list_sources manage the namespace.
- Inputs and result limits are validated. SQL values are parameterized.

## Retrieval evaluation

Use a small, manually labelled query set with expected relevant source IDs:

    from simba_core.knowledge import KnowledgeStore, evaluate_retrieval

    store = KnowledgeStore("artifacts/knowledge.sqlite3", "evaluation")
    report = evaluate_retrieval(
        store,
        [
            {"query": "tokenizer vocabulary", "relevant_source_ids": ["tokenizer-notes"]},
            {"query": "training checkpoint", "relevant_source_ids": ["training-guide"]},
        ],
        k=5,
    )

The report includes mean precision@k, recall@k, mean reciprocal rank, and hit rate. Relevance labels are supplied by the evaluator; these metrics do not establish factual truth, answer entailment, or broad real-world retrieval quality. Keep the evaluation queries and relevance labels separate from the documents used to tune retrieval.

## Scope and limits

This is deterministic lexical retrieval, not semantic embedding search. It does not generate answers, verify source truth, or claim that retrieved text entails an answer. A downstream response must cite the returned source labels and should pass factual claims through SIMBA's evidence-verification layer.

## Test

Run:

    python -m pytest tests/test_knowledge.py tests/test_knowledge_evaluation.py -q
