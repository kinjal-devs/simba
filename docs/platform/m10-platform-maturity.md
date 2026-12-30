# M10 — Platform maturity and complete SIMBA platform

M10 adds local persistence, model inventory/integrity checks, a composition root, and read-only diagnostics.

## Persistent memory

MemoryStore uses SQLite from the Python standard library. Every store instance is scoped to an explicit namespace, so separate user namespaces do not read one another's records. Writes are transactional; values are JSON-validated; values are limited to 1 MiB; optional TTL expiry is supported. The database remains on the local filesystem and is not synchronized to a server.

The application must choose a stable, non-sensitive namespace identifier. Do not store credentials, secrets, or highly sensitive personal information in ordinary memory records.

## Model inventory

ModelRegistry inventories .simba artifacts stored beneath its configured root, records SHA-256 and file size, and verifies integrity before use. It does not download models, execute them, or load untrusted files automatically.

## Diagnostics

PlatformRuntime composes local memory, knowledge retrieval, registered tools, multimodal routing, and model inventory. Its read-only health report checks that the memory and knowledge SQLite databases can be opened in read-only mode, verifies registered model hashes, reports disk capacity, and reports native-library status when a path is supplied. It does not make network requests or modify source/model files during the diagnostic checks.

An omitted native-library path is reported as `not_configured`, not as a successful native-library check. A supplied but missing library degrades the report. A passing health report confirms component availability, not model quality or successful semantic inference.

Run:

```sh
python -m simba_core.platform.cli --data-dir ./simba-data --namespace local-user
```

## Acceptance boundaries

- Python unit tests cover namespace isolation, persistence, TTL, invalid JSON values, model integrity/tampering, path confinement, database readability, and read-only health reporting.
- Full CI must pass Python, lint, native build, CTest, and Python/C++ parity.
- Termux and Android device validation must be performed on the target device before claiming device readiness.
- A model artifact passing hash verification is not evidence of model quality or safety.
- A component health check does not prove an end-to-end user task works.

All functionality uses the Python standard library and existing SIMBA components. No paid APIs, hosted inference, or cloud storage are required.
