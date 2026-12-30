"""Command-line read-only platform diagnostics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from simba_core.platform.runtime import PlatformRuntime


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect local SIMBA platform readiness.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--namespace", default="default")
    parser.add_argument("--native-library", type=Path)
    args = parser.parse_args()
    report = PlatformRuntime(args.data_dir, args.namespace).health(args.native_library)
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
