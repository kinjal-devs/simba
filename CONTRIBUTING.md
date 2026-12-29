# Contributing to SIMBA

## Development rules

- Keep changes focused on one component or milestone.
- Add tests for behavior and failure cases.
- Document public interfaces and file-format changes.
- Do not commit datasets, checkpoints, credentials, API keys, or generated model artifacts.
- Do not add a dependency without recording why it is needed and checking its license.
- Do not claim a feature is complete until its automated tests pass.

## Local checks

```bash
python -m pip install -e ".[dev]"
python -m pytest
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build --output-on-failure
```

## Upstream code

Before adapting or copying upstream code, record the source URL, exact revision, license, modifications, and required notices. Review model and dataset terms independently from source-code terms.
