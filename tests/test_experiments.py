import pytest

from simba_core.training.experiments import best_experiment, record_experiment


def test_experiment_ledger_selects_lowest_validation_loss(tmp_path):
    path = tmp_path / "experiments.jsonl"
    record_experiment(path, name="baseline", config={"seed": 1}, validation_report={"split": "validation", "loss": 2.0})
    record_experiment(path, name="candidate", config={"seed": 2}, validation_report={"split": "validation", "loss": 1.5})
    assert best_experiment(path)["name"] == "candidate"


def test_experiment_ledger_refuses_test_metric_for_selection(tmp_path):
    with pytest.raises(ValueError):
        record_experiment(tmp_path / "experiments.jsonl", name="bad", config={}, validation_report={"split": "test", "loss": 0.5})
