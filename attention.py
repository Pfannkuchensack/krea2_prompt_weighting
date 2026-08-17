"""Attention processor that applies per-token prompt weights.

Derived from the ComfyUI-KJNodes ``Krea2PromptWeight`` node by kijai (GPL-3.0): the mechanism of
scaling a token's value vector and biasing its key column is his. The vectorised application, the
combination with Krea-2's regional attention mask and the dtype handling are original work.

Extends the core memory-efficient processor rather than replacing it, so the grouped-query attention
handling (48 query / 12 KV heads expanded to avoid the O(seq^2) math backend) stays in one place.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from diffusers.models.embeddings import apply_rotary_emb
from torch.nn.attention import sdpa_kernel

from invokeai.backend.krea2.attention import _KREA2_SDPA_BACKENDS, Krea2RegionalPromptingState


@dataclass
class Krea2WeightedAttentionState(Krea2RegionalPromptingState):
    """Shared per-forward state: the core's attention mask plus this pack's value scale.

    The key bias is not stored separately -- it is folded into ``attention_mask`` once per conditioning,
    so the processor only ever deals with one mask.
    """

    value_scale: torch.Tensor | None = None

    def set_value_scale(self, value_scale: torch.Tensor | None) -> None:
        self.value_scale = value_scale

    def clear(self) -> None:
        self.attention_mask = None
        self.value_scale = None


class Krea2WeightedAttnProcessor:
    """Applies the value scale and the (already folded in) key bias on top of the core behaviour."""

    def __init__(
        self,
        state: Krea2WeightedAttentionState | None = None,
        apply_regional_mask: bool = True,
    ) -> None:
        self.state = state
        self.apply_regional_mask = apply_regional_mask

    def _shared_mask(self, sequence_length: int) -> torch.Tensor | None:
        if self.state is None or self.state.attention_mask is None or not self.apply_regional_mask:
            return None
        mask = self.state.attention_mask
        # A regional mask is (S, S); a pure key bias is (B, 1, 1, S) broadcasting over query rows. Either
        # way it must address exactly this conditioning, so a stale mask from the other CFG pass fails loudly.
        valid = mask.shape[-1] == sequence_length and (mask.ndim != 2 or mask.shape[0] == sequence_length)
        if not valid:
            raise ValueError(
                f"Krea-2 attention mask shape {tuple(mask.shape)} does not match the transformer "
                f"sequence length {sequence_length}."
            )
        return mask

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        sequence_length = hidden_states.shape[1]
        shared = self._shared_mask(sequence_length)
        if shared is not None:
            attention_mask = shared if attention_mask is None else attention_mask & shared

        query = attn.to_q(hidden_states).unflatten(-1, (attn.num_heads, attn.head_dim))
        key = attn.to_k(hidden_states).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
        value = attn.to_v(hidden_states).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
        gate = attn.to_gate(hidden_states)

        # Per-token weighting: scale each token's value vector while value is still
        # (B, S, num_kv_heads, head_dim), so this costs 12 heads' worth of multiply instead of 48.
        if self.state is not None and self.state.value_scale is not None:
            value_scale = self.state.value_scale
            if value_scale.shape[1] != sequence_length:
                raise ValueError(
                    f"Krea-2 value scale length {value_scale.shape[1]} does not match the transformer "
                    f"sequence length {sequence_length}."
                )
            value = value * value_scale.to(dtype=value.dtype)

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        # Expand K/V heads to the query head count so enable_gqa (math backend only) is not needed.
        if attn.num_heads != attn.num_kv_heads:
            repeats = attn.num_heads // attn.num_kv_heads
            key = key.repeat_interleave(repeats, dim=1)
            value = value.repeat_interleave(repeats, dim=1)

        # A float mask carries the key bias as an additive pre-softmax term. Unlike a bool mask, SDPA
        # requires it to match the query dtype exactly ("invalid dtype for bias"), and the query dtype is
        # only settled at runtime for quantized/fp8 transformers.
        if attention_mask is not None and attention_mask.is_floating_point():
            attention_mask = attention_mask.to(dtype=query.dtype)

        with sdpa_kernel(_KREA2_SDPA_BACKENDS):
            hidden_states = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask)

        hidden_states = hidden_states.transpose(1, 2).flatten(2, 3)
        hidden_states = hidden_states * torch.sigmoid(gate)
        return attn.to_out[0](hidden_states)


def build_weighted_attention_processors(
    transformer,
    state: Krea2WeightedAttentionState,
) -> dict[str, Krea2WeightedAttnProcessor]:
    """Wire the processors, mirroring core's block policy.

    Regional masks apply to alternating main blocks, as in core. Per-token weights apply to every main
    block, matching the reference ComfyUI node -- with a broadcast key bias that costs nothing there is
    no reason to halve the effect.

    Only ``transformer_blocks.*`` get the state. ``text_fusion.layerwise_blocks.*`` also uses
    Krea2Attention, but its attention sequence axis is the 12 tapped encoder layers rather than prompt
    tokens, so a token-length mask or value scale there would silently weight the wrong thing.
    """
    processors: dict[str, Krea2WeightedAttnProcessor] = {}
    for name in transformer.attn_processors:
        match = re.fullmatch(r"transformer_blocks\.(\d+)\.attn\.processor", name)
        block_index = int(match.group(1)) if match is not None else None
        processors[name] = Krea2WeightedAttnProcessor(
            state=state if block_index is not None else None,
            apply_regional_mask=block_index is not None and block_index % 2 == 0,
        )
    return processors


def build_attention_vectors(
    token_weights: torch.Tensor,
    strength: float,
    image_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Expand per-token weights to joint-sequence value scale and key bias.

    Text tokens come first in the joint stream, so image positions are padded with the neutral 1.0 / 0.0.
    Returns None when nothing would change, keeping the unweighted path on the core code path.
    """
    from .prompt_weights import derive_attention_weights

    value_scale, key_bias = derive_attention_weights(token_weights, strength)
    if bool((value_scale == 1.0).all()) and bool((key_bias == 0.0).all()):
        return None

    batch_size = token_weights.shape[0]
    value_scale = torch.cat([value_scale, value_scale.new_ones((batch_size, image_seq_len))], dim=1)
    key_bias = torch.cat([key_bias, key_bias.new_zeros((batch_size, image_seq_len))], dim=1)
    return value_scale[:, :, None, None], key_bias[:, None, None, :]


def combine_mask_and_bias(
    regional_mask: torch.Tensor | None,
    key_bias: torch.Tensor | None,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """Fold the key bias into the regional mask once per conditioning, never per block.

    Measured on an RTX 4090 (torch 2.7.1+cu128): a float mask stays on the memory-efficient SDPA kernel
    and is cheaper than the bool mask core uses, since SDPA converts bool to float internally anyway.
    """
    if key_bias is None:
        return regional_mask
    if regional_mask is None:
        return key_bias.to(dtype)
    # finfo.min rather than -inf: a MATH fallback would turn a fully-masked query row into NaN. Flatten
    # the bias to (1, S) first so the result stays (S, S) instead of growing leading axes.
    return torch.where(regional_mask, key_bias.reshape(1, -1).to(dtype), torch.finfo(dtype).min)
