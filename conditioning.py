"""Conditioning type that carries per-token prompt weights alongside the Krea-2 embeddings.

The linear/canvas graph builders wire only `conditioning` from the prompt node into denoise, so the
weights have to ride *inside* the conditioning object -- a second node output would never be connected.
`Krea2ConditioningInfo` is a plain dataclass, so subclassing it and registering the subclass with
torch's safe-globals allowlist is enough: it round-trips through the conditioning serializer under
`weights_only=True` and stays `isinstance` of the core type, so unmodified core code paths still work.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from invokeai.backend.stable_diffusion.diffusion.conditioning_data import (
    ConditioningFieldData,
    Krea2ConditioningInfo,
)


@dataclass
class Krea2WeightedConditioningInfo(Krea2ConditioningInfo):
    """Krea-2 conditioning plus a per-token weight vector aligned with the sequence axis."""

    token_weights: torch.Tensor | None = None
    """Per-token prompt weights. Shape: (batch_size, seq_len). 1.0 is neutral; None means unweighted."""

    def to(self, device: torch.device | None = None, dtype: torch.dtype | None = None):
        if self.token_weights is not None:
            self.token_weights = self.token_weights.to(device=device)
        return super().to(device=device, dtype=dtype)


def register_safe_globals() -> None:
    """Allow the conditioning serializer to unpickle this pack's conditioning subclass.

    `add_safe_globals` is additive, so this extends the core allowlist rather than replacing it. Must run
    at pack import time, before any node saves or loads a weighted conditioning.
    """
    torch.serialization.add_safe_globals(
        [ConditioningFieldData, Krea2ConditioningInfo, Krea2WeightedConditioningInfo]
    )


def get_token_weights(conditioning: Krea2ConditioningInfo) -> torch.Tensor | None:
    """Read weights off a conditioning that may or may not carry them."""
    return getattr(conditioning, "token_weights", None)
