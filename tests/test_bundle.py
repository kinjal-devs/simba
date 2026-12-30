from __future__ import annotations

import zipfile

import pytest

from simba_core.bundle import create_bundle


def test_offline_bundle_contains_runtime_model_and_browser_client(tmp_path) -> None:
    model = tmp_path / "tiny.simba"
    library = tmp_path / "libsimba.so"
    output = tmp_path / "offline.zip"
    model.write_bytes(b"SIMBA01")
    library.write_bytes(b"native-library")

    result = create_bundle(model, library, output)
    assert result == output
    with zipfile.ZipFile(result) as archive:
        names = set(archive.namelist())
        assert "model.simba" in names
        assert "libsimba.so" in names
        assert "simba_core/server.py" in names
        assert "simba_core/web/index.html" in names
        assert "run.sh" in names
        assert "run.bat" in names


def test_offline_bundle_rejects_non_simba_model(tmp_path) -> None:
    model = tmp_path / "model.bin"
    library = tmp_path / "libsimba.so"
    model.write_bytes(b"not a simba file")
    library.write_bytes(b"native-library")
    with pytest.raises(ValueError, match=".simba"):
        create_bundle(model, library, tmp_path / "offline.zip")
