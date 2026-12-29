"""A small, dependency-free byte-level BPE tokenizer.

The first 4 IDs are reserved special tokens, the next 256 IDs represent
individual UTF-8 bytes, and learned merge IDs follow in training order.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
BYTE_OFFSET = 4
SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")
FORMAT_NAME = "simba-byte-bpe"
FORMAT_VERSION = 1
BASE_VOCAB_SIZE = BYTE_OFFSET + 256


@dataclass(frozen=True)
class Merge:
    """One ordered BPE merge; token_id is assigned monotonically."""

    left_id: int
    right_id: int
    token_id: int
    token_bytes: bytes


class BPETrainer:
    """Train byte-level BPE merges with deterministic tie-breaking."""

    def __init__(self, vocab_size: int = 512, min_frequency: int = 2) -> None:
        if vocab_size < BASE_VOCAB_SIZE:
            raise ValueError(f"vocab_size must be at least {BASE_VOCAB_SIZE}")
        if min_frequency < 1:
            raise ValueError("min_frequency must be at least 1")
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency

    @staticmethod
    def _apply_pair(sequence: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        output: list[int] = []
        index = 0
        while index < len(sequence):
            if (
                index + 1 < len(sequence)
                and sequence[index] == pair[0]
                and sequence[index + 1] == pair[1]
            ):
                output.append(new_id)
                index += 2
            else:
                output.append(sequence[index])
                index += 1
        return output

    def train(self, documents: Iterable[str]) -> Tokenizer:
        sequences: list[list[int]] = []
        token_bytes: dict[int, bytes] = {
            BYTE_OFFSET + value: bytes((value,)) for value in range(256)
        }

        for document in documents:
            if not isinstance(document, str):
                raise TypeError("documents must contain strings")
            if document:
                sequences.append([BYTE_OFFSET + value for value in document.encode("utf-8")])

        merges: list[Merge] = []
        while BASE_VOCAB_SIZE + len(merges) < self.vocab_size:
            pair_counts: Counter[tuple[int, int]] = Counter()
            for sequence in sequences:
                pair_counts.update(pairwise(sequence))

            if not pair_counts:
                break

            highest_count = max(pair_counts.values())
            if highest_count < self.min_frequency:
                break

            # Stable tie-breaking makes training reproducible across runs.
            pair = min(pair for pair, count in pair_counts.items() if count == highest_count)
            new_id = BASE_VOCAB_SIZE + len(merges)
            merged_bytes = token_bytes[pair[0]] + token_bytes[pair[1]]
            merges.append(Merge(pair[0], pair[1], new_id, merged_bytes))
            token_bytes[new_id] = merged_bytes
            sequences = [self._apply_pair(sequence, pair, new_id) for sequence in sequences]

        return Tokenizer(merges)


class Tokenizer:
    """Encode/decode text using a fixed byte vocabulary and ordered merges."""

    def __init__(self, merges: Iterable[Merge] = ()) -> None:
        self.merges = tuple(merges)
        self._token_bytes: dict[int, bytes] = {
            BYTE_OFFSET + value: bytes((value,)) for value in range(256)
        }
        seen_pairs: set[tuple[int, int]] = set()

        for expected_id, merge in enumerate(self.merges, start=BASE_VOCAB_SIZE):
            pair = (merge.left_id, merge.right_id)
            if merge.token_id != expected_id:
                raise ValueError("merge token IDs must be contiguous and ordered")
            if merge.left_id not in self._token_bytes or merge.right_id not in self._token_bytes:
                raise ValueError("merge references a token that has not been defined")
            if pair in seen_pairs:
                raise ValueError("duplicate merge pair")
            expected_bytes = self._token_bytes[merge.left_id] + self._token_bytes[merge.right_id]
            if merge.token_bytes != expected_bytes:
                raise ValueError("merge token bytes do not match its child tokens")
            self._token_bytes[merge.token_id] = merge.token_bytes
            seen_pairs.add(pair)

    @property
    def vocab_size(self) -> int:
        return BASE_VOCAB_SIZE + len(self.merges)

    def encode(
        self, text: str, *, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        token_ids = [BYTE_OFFSET + value for value in text.encode("utf-8")]
        for merge in self.merges:
            token_ids = BPETrainer._apply_pair(
                token_ids, (merge.left_id, merge.right_id), merge.token_id
            )
        if add_bos:
            token_ids.insert(0, BOS_ID)
        if add_eos:
            token_ids.append(EOS_ID)
        return token_ids

    def decode_bytes(self, token_ids: Iterable[int]) -> bytes:
        """Decode token IDs to raw bytes without losing incomplete UTF-8 tails."""
        output = bytearray()
        for token_id in token_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError("token IDs must be integers")
            if token_id in (PAD_ID, BOS_ID, EOS_ID):
                continue
            if token_id == UNK_ID:
                output.extend("\ufffd".encode("utf-8"))
                continue
            token = self._token_bytes.get(token_id)
            if token is None:
                raise ValueError(f"token ID out of range: {token_id}")
            output.extend(token)
        return bytes(output)

    def decode(self, token_ids: Iterable[int], *, errors: str = "strict") -> str:
        if errors not in ("strict", "replace", "ignore"):
            raise ValueError("errors must be 'strict', 'replace', or 'ignore'")
        return self.decode_bytes(token_ids).decode("utf-8", errors=errors)

    def save(self, path: str | Path) -> None:
        """Write a portable, versioned JSON tokenizer specification."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": FORMAT_NAME,
            "version": FORMAT_VERSION,
            "byte_offset": BYTE_OFFSET,
            "special_tokens": list(SPECIAL_TOKENS),
            "merges": [
                {
                    "left_id": merge.left_id,
                    "right_id": merge.right_id,
                    "token_bytes_hex": merge.token_bytes.hex(),
                }
                for merge in self.merges
            ],
        }
        destination.write_text(
            json.dumps(payload, ensure_ascii=True, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> Tokenizer:
        """Load and validate a tokenizer specification."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError("tokenizer file must contain a JSON object")
        if payload.get("format") != FORMAT_NAME:
            raise ValueError("unsupported tokenizer format")
        if payload.get("version") != FORMAT_VERSION:
            raise ValueError("unsupported tokenizer version")
        if payload.get("byte_offset") != BYTE_OFFSET:
            raise ValueError("incompatible byte token offset")
        if payload.get("special_tokens") != list(SPECIAL_TOKENS):
            raise ValueError("incompatible special token definitions")
        raw_merges = payload.get("merges")
        if not isinstance(raw_merges, list):
            raise TypeError("merges must be a list")

        merges: list[Merge] = []
        for index, item in enumerate(raw_merges):
            if not isinstance(item, dict):
                raise TypeError(f"merge {index} must be an object")
            left_id = item.get("left_id")
            right_id = item.get("right_id")
            if (
                isinstance(left_id, bool)
                or not isinstance(left_id, int)
                or isinstance(right_id, bool)
                or not isinstance(right_id, int)
            ):
                raise TypeError(f"merge {index} child IDs must be integers")
            token_hex = item.get("token_bytes_hex")
            if not isinstance(token_hex, str):
                raise TypeError(f"merge {index} token bytes must be hexadecimal text")
            try:
                token_bytes = bytes.fromhex(token_hex)
            except ValueError as exc:
                raise ValueError(f"merge {index} contains invalid hexadecimal bytes") from exc
            merges.append(
                Merge(
                    left_id=left_id,
                    right_id=right_id,
                    token_id=BASE_VOCAB_SIZE + index,
                    token_bytes=token_bytes,
                )
            )
        return cls(merges)
