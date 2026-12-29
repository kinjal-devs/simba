"""Token-window dataset for next-token language-model training."""

from __future__ import annotations

import torch
from torch.utils.data import Dataset


class TokenBlockDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Create fixed-length input/next-token target windows from token IDs."""

    def __init__(
        self,
        token_ids: list[int] | torch.Tensor,
        block_size: int,
        stride: int | None = None,
    ) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.tokens = torch.as_tensor(token_ids, dtype=torch.long)
        if self.tokens.ndim != 1:
            raise ValueError("token_ids must be one-dimensional")
        self.block_size = block_size
        self.stride = block_size if stride is None else stride
        if self.stride <= 0:
            raise ValueError("stride must be positive")
        if self.tokens.numel() < block_size + 1:
            raise ValueError("need at least block_size + 1 tokens")

    def __len__(self) -> int:
        return 1 + (self.tokens.numel() - self.block_size - 1) // self.stride

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0 or index >= len(self):
            raise IndexError(index)
        start = index * self.stride
        window = self.tokens[start : start + self.block_size + 1]
        return window[:-1], window[1:]
