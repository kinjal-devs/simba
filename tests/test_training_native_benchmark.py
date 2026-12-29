import os

import pytest

from simba_core.training.native_benchmark import benchmark_native_generation


def test_native_benchmark_measures_runs_and_output_health(tmp_path):
    executable = tmp_path / "fake-simba-generate"
    executable.write_text(
        "#!/usr/bin/env python3\nprint('SIMBA generated output')\n",
        encoding="utf-8",
    )
    executable.chmod(executable.stat().st_mode | 0o111)
    model = tmp_path / "model.simba"
    model.write_bytes(b"SIMBA01\\0")

    report = benchmark_native_generation(
        executable, model, "hello", max_new_tokens=8, repeats=2
    )
    assert report["runs"] == 2
    assert report["empty_outputs"] == 0
    assert report["mean_latency_seconds"] > 0
    assert report["samples"][0]["output"] == "SIMBA generated output"


def test_native_benchmark_validates_paths_and_settings(tmp_path):
    model = tmp_path / "model.simba"
    model.write_bytes(b"model")
    with pytest.raises(FileNotFoundError):
        benchmark_native_generation(tmp_path / "missing", model, "hello")
    with pytest.raises(ValueError):
        benchmark_native_generation(
            tmp_path / "missing", model, "hello", max_new_tokens=0
        )
