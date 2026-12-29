"""Small decoder-only Transformer with RoPE, RMSNorm, GQA and SwiGLU."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from simba_core.model.config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dimension: int, epsilon: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dimension))
        self.epsilon = epsilon

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        normalized = value * torch.rsqrt(value.float().pow(2).mean(dim=-1, keepdim=True) + self.epsilon)
        return normalized.to(dtype=value.dtype) * self.weight


def _apply_rope(value: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    head_dim = value.shape[-1]
    inverse = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=value.device, dtype=torch.float32) / head_dim)
    )
    angles = torch.outer(positions.float(), inverse)
    angles = torch.repeat_interleave(angles, 2, dim=-1)
    cosine = angles.cos().to(dtype=value.dtype)[None, None, :, :]
    sine = angles.sin().to(dtype=value.dtype)[None, None, :, :]
    paired = value.reshape(*value.shape[:-1], head_dim // 2, 2)
    rotated = torch.stack((-paired[..., 1], paired[..., 0]), dim=-1).flatten(-2)
    return value * cosine + rotated * sine


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.d_model // config.n_heads
        self.rope_theta = config.rope_theta
        self.dropout = config.dropout
        self.q_proj = nn.Linear(config.d_model, config.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.attention_dropout = nn.Dropout(config.dropout)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        batch, length, _ = value.shape
        query = self.q_proj(value).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        key = self.k_proj(value).view(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
        val = self.v_proj(value).view(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
        positions = torch.arange(length, device=value.device)
        query = _apply_rope(query, positions, self.rope_theta)
        key = _apply_rope(key, positions, self.rope_theta)

        if self.n_kv_heads != self.n_heads:
            repeats = self.n_heads // self.n_kv_heads
            key = key.repeat_interleave(repeats, dim=1)
            val = val.repeat_interleave(repeats, dim=1)

        scores = (query @ key.transpose(-2, -1)) * (self.head_dim ** -0.5)
        causal = torch.ones(length, length, device=value.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~causal, torch.finfo(scores.dtype).min)
        weights = F.softmax(scores.float(), dim=-1).to(dtype=scores.dtype)
        weights = self.attention_dropout(weights)
        attended = weights @ val
        attended = attended.transpose(1, 2).contiguous().view(batch, length, -1)
        return self.out_proj(attended)


class SwiGLU(nn.Module):
    def __init__(self, dimension: int, dropout: float) -> None:
        super().__init__()
        hidden = 4 * dimension
        self.gate = nn.Linear(dimension, hidden, bias=False)
        self.up = nn.Linear(dimension, hidden, bias=False)
        self.down = nn.Linear(hidden, dimension, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down(F.silu(self.gate(value)) * self.up(value)))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.d_model)
        self.attention = CausalSelfAttention(config)
        self.feed_forward_norm = RMSNorm(config.d_model)
        self.feed_forward = SwiGLU(config.d_model, config.dropout)
        self.residual_dropout = nn.Dropout(config.dropout)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = value + self.residual_dropout(self.attention(self.attention_norm(value)))
        return value + self.residual_dropout(self.feed_forward(self.feed_forward_norm(value)))


class SIMBATransformer(nn.Module):
    """Predict the next token at each position in an input token sequence."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layers))
        self.final_norm = RMSNorm(config.d_model)
        self.output = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, input_ids: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.shape[1] > self.config.context_length:
            raise ValueError("input sequence exceeds configured context_length")
        value = self.embedding_dropout(self.token_embedding(input_ids))
        for block in self.blocks:
            value = block(value)
        logits = self.output(self.final_norm(value))
        loss = None
        if targets is not None:
            if targets.shape != input_ids.shape:
                raise ValueError("targets must have the same shape as input_ids")
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss
