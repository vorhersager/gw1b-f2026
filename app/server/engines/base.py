"""What every engine offers, whatever network it runs.

An engine runs one kind of network on the CPU and exposes what the page shows of a forward pass. The API, the trace
(server/trace.py) and the page use only this interface, so a new kind of network needs a new engine and nothing else.

To add one: subclass Engine, register it in server/engines/__init__.py, and name it in a registry entry (`engine:`).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np


@dataclass
class Activations:
    """One forward pass, at the last position that was fed in."""
    resid: np.ndarray      # [L + 1, d] float32: the residual stream after the embedding and after every block
    final: np.ndarray      # [d] float32: after the final norm, what the output head reads
    attn: np.ndarray       # [L, H, S] float32: per block and head, the attention over all S positions so far


class Engine(ABC):
    name: ClassVar[str]
    capabilities: ClassVar[tuple[str, ...]] = ("generate", "attention", "activations")

    # -- before any weight is loaded ----------------------------------------------------------------------------
    @classmethod
    @abstractmethod
    def describe(cls, folder: str) -> dict[str, Any]:
        """The architecture, read from the model's configuration file. Every engine answers with these names:
        n_layers, d_model, n_heads, n_kv_heads, head_dim, d_ff, vocab_size, max_seq_len, activation, norm, pos,
        tie_embeddings, n_params."""

    # -- the loaded model ---------------------------------------------------------------------------------------
    @abstractmethod
    def __init__(self, folder: str): ...

    max_seq_len: int
    eos_id: int | None
    bos_id: int | None

    @abstractmethod
    def tokenizer_facts(self) -> dict[str, Any]: ...

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        """Text -> token ids, without added start or end tokens."""

    @abstractmethod
    def decode(self, ids: list[int]) -> str: ...

    @abstractmethod
    def piece(self, token_id: int) -> str:
        """One token as it is displayed, with its leading space."""

    @abstractmethod
    def reset(self) -> None:
        """Forget the context (the key/value cache)."""

    @abstractmethod
    def forward(self, tokens: list[int], trace: bool = True) -> tuple[np.ndarray, Activations | None]:
        """Feed new tokens after the ones fed since reset(). Returns the logits of the last position [V] as float64
        and, with trace, its activations."""

    def close(self) -> None:
        """Release the weights."""
