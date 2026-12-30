"""Create a self-contained offline SIMBA server bundle."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def create_bundle(model_path: Path, library_path: Path, output_path: Path) -> Path:
    model_path = model_path.resolve()
    library_path = library_path.resolve()
    output_path = output_path.resolve()
    if not model_path.is_file() or model_path.suffix.lower() != ".simba":
        raise ValueError("model must be an existing .simba file")
    if not library_path.is_file():
        raise ValueError("native library does not exist")
    package_root = Path(__file__).resolve().parent
    required = (
        package_root / "__init__.py",
        package_root / "server.py",
        package_root / "web" / "index.html",
    )
    if not all(path.is_file() for path in required):
        raise FileNotFoundError("SIMBA server package or browser client is incomplete")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    library_name = library_path.name
    readme = (
        "SIMBA offline bundle\n\n"
        "Requirements: Python 3.10+ and a compatible native runtime library.\n"
        "No network access or paid API is required after this bundle is present.\n\n"
        "Linux / Termux / macOS: make run.sh executable and run ./run.sh.\n"
        "Windows: run run.bat.\n"
        "Then open http://127.0.0.1:8787 in a browser.\n"
    )
    shell = (
        "#!/usr/bin/env sh\n"
        "set -eu\n"
        'DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"\n'
        'PYTHONPATH="$DIR" exec python -m simba_core.server '
        '--model "$DIR/model.simba" --library "$DIR/' + library_name +
        '" --host 127.0.0.1 --port 8787\n'
    )
    windows = (
        "@echo off\r\n"
        "set PYTHONPATH=%~dp0;%PYTHONPATH%\r\n"
        'python -m simba_core.server --model "%~dp0model.simba" '
        '--library "%~dp0' + library_name + '" --host 127.0.0.1 --port 8787\r\n'
    )
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.write(model_path, "model.simba")
        archive.write(library_path, library_name)
        archive.write(required[0], "simba_core/__init__.py")
        archive.write(required[1], "simba_core/server.py")
        archive.write(required[2], "simba_core/web/index.html")
        archive.writestr("README_OFFLINE.txt", readme)
        archive.writestr("run.sh", shell)
        archive.writestr("run.bat", windows)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Package SIMBA for offline use.")
    parser.add_argument("--model", required=True, type=Path, help="Input .simba model")
    parser.add_argument("--library", required=True, type=Path, help="Built native shared library")
    parser.add_argument("--output", required=True, type=Path, help="Output ZIP archive")
    args = parser.parse_args()
    result = create_bundle(args.model, args.library, args.output)
    print(f"Offline bundle created: {result}")


if __name__ == "__main__":
    main()
