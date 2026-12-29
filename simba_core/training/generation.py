"""Simple deterministic greedy generation for the reference Transformer."""

from __future__ import annotations

import torch

from simba_core.model import SIMBATransformer


@torch.no_grad()
def generate_tokens(
    model: SIMBATransformer,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    eos_token_id: int | None = None,
) -> torch.Tensor:
    """Append greedy next-token predictions and return prompt plus generated IDs."""
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("input_ids must have shape [1, non-empty sequence]")
    if input_ids.dtype != torch.long:
        raise TypeError("input_ids must use torch.long token IDs")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative")
    if eos_token_id is not None and not 0 <= eos_token_id < model.config.vocab_size:
        raise ValueError("eos_token_id is outside the model vocabulary")

    device = next(model.parameters()).device
    generated = input_ids.to(device).clone()
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            context = generated[:, -model.config.context_length :]
            logits, _ = model(context)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat((generated, next_token), dim=1)
            if eos_token_id is not None and int(next_token.item()) == eos_token_id:
                break
    finally:
        model.train(was_training)
    return generated
