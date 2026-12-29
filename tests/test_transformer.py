import pytest

torch = pytest.importorskip("torch")

from simba_core.model import ModelConfig, SIMBATransformer  # noqa: E402


def tiny_model() -> SIMBATransformer:
    return SIMBATransformer(
        ModelConfig(
            vocab_size=300,
            context_length=8,
            d_model=16,
            n_layers=1,
            n_heads=2,
            n_kv_heads=1,
        )
    )


def test_forward_shapes_and_loss() -> None:
    model = tiny_model()
    inputs = torch.randint(0, 300, (2, 8))
    logits, loss = model(inputs, inputs)
    assert logits.shape == (2, 8, 300)
    assert loss is not None and torch.isfinite(loss)


def test_future_tokens_do_not_change_previous_logits() -> None:
    torch.manual_seed(1)
    model = tiny_model().eval()
    first = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11]])
    changed = first.clone()
    changed[0, 5:] = torch.tensor([20, 21, 22])
    with torch.no_grad():
        original_logits, _ = model(first)
        changed_logits, _ = model(changed)
    torch.testing.assert_close(original_logits[:, :5], changed_logits[:, :5])


def test_context_length_is_enforced() -> None:
    model = tiny_model()
    with pytest.raises(ValueError, match="context_length"):
        model(torch.ones((1, 9), dtype=torch.long))
