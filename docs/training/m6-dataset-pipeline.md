# M6.1 — Dataset preparation

SIMBA's M6 dataset pipeline is local-first and deterministic. It accepts UTF-8 TXT,
JSON and JSONL files. JSON inputs may be a text string, an array of text strings, or
objects with a string "text" field. Unsupported file extensions are ignored when
scanning directories; malformed supported files fail with a source location.

## Prepare and split data in Python

    from simba_core.training.corpus import (
        load_documents, split_documents, build_manifest, write_manifest
    )

    documents, blank_records = load_documents(["data/corpus"])
    splits = split_documents(
        documents, validation_fraction=0.05, test_fraction=0.05,
        blank_records_removed=blank_records,
    )
    manifest = build_manifest(
        splits, validation_fraction=0.05, test_fraction=0.05
    )
    write_manifest("artifacts/dataset-manifest.json", manifest)

## Guarantees and limitations

- Text is Unicode NFC-normalized, line endings are normalized, and outer whitespace is stripped.
- Exact duplicates are removed before splitting, preventing exact-document leakage across splits.
- Whole documents are assigned deterministically using their content SHA-256.
- The training split is kept non-empty when at least one unique document exists.
- The manifest records split membership by source filename and content hash, plus a stable dataset fingerprint.
- Malformed UTF-8, malformed JSON and invalid record shapes fail explicitly.
- Near-duplicate detection, CSV ingestion, language classification and tokenizer-aware splitting are not yet included.
- Small datasets may produce empty validation or test splits. Increase the corpus size or adjust fractions; do not silently treat missing evaluation data as a passing quality gate.
