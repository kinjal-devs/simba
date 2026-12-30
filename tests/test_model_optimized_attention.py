import pytest

torch = pytest.importorskip("torch")

from simba_core.model import ModelConfig, SIMBATransformer


def test_optimized_causal_attention_preserves_autoregressive_mask():
    torch.manual_seed(7)
    model = SIMBATransformer(
        ModelConfig(
            vocab_size=32,
            context_length=8,
            d_model=16,
            n_layers=1,
            n_heads=4,
            n_kv_heads=2,
            dropout=0.0,
        )
    ).eval()
    prefix = torch.tensor([[1, 2, 3]])
    extended = torch.tensor([[1, 2, 3, 9, 10]])
    with torch.no_grad():
        prefix_logits, _ = model(prefix)
        extended_logits, _ = model(extended)
    assert torch.allclose(prefix_logits, extended_logits[:, :3], atol=1e-5, rtol=1e-5)


def test_optimized_attention_supports_training_gradients():
    model = SIMBATransformer(
        ModelConfig(
            vocab_size=32,
            context_length=8,
            d_model=16,
            n_layers=1,
            n_heads=4,
            n_kv_heads=2,
            dropout=0.0,
        )
    )
    inputs = torch.randint(0, 32, (2, 5))
    _, loss = model(inputs, inputs)
    assert loss is not None
    loss.backward()
    assert model.token_embedding.weight.grad is not None
