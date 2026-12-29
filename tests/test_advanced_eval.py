import pytest

from simba_core.training.advanced_eval import summarize_capabilities


def test_task_sliced_scores():
    result = summarize_capabilities([{"task": "reasoning", "score": 1}, {"task": "coding", "score": .5}])
    assert result["example_count"] == 2 and result["tasks"]["coding"]["mean_score"] == .5


def test_invalid_score_rejected():
    with pytest.raises(ValueError):
        summarize_capabilities([{"task": "math", "score": 2}])
