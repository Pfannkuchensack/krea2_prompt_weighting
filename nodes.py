"""Krea-2 nodes with per-token prompt weighting.

These deliberately register under the *core* node type ids, replacing the built-in Krea-2 nodes. That
is what makes the feature available in Generate and Canvas: `buildKrea2Graph.ts` emits those type ids
directly, so a node under a new id would only ever be reachable from the workflow editor.

Subclassing keeps the override field-compatible by construction -- every core field is inherited, and
the new fields are optional with defaults, so a graph built by the frontend still validates.

Four nodes are overridden, not two: the rebalance and seed-variance nodes rebuild the conditioning
dataclass, so leaving them on the core implementation would silently drop the weights as soon as a user
enables either of them in the linear UI.
"""

# NOTE: no `from __future__ import annotations` here. InvokeAI validates every invocation at startup by
# reading the return annotation of `invoke()` and checking it against the registered output classes.
# Postponed evaluation turns that annotation into a plain string, which fails the check and then crashes
# the startup validator itself. Keep annotations eager in any module that defines invocations.

from contextlib import ExitStack
from typing import Any

import torch

from invokeai.app.invocations.baseinvocation import Classification, invocation
from invokeai.app.invocations.fields import InputField, Krea2ConditioningField
from invokeai.app.invocations.krea2_conditioning_rebalance import Krea2ConditioningRebalanceInvocation
from invokeai.app.invocations.krea2_denoise import Krea2DenoiseInvocation
from invokeai.app.invocations.krea2_seed_variance import Krea2SeedVarianceInvocation
from invokeai.app.invocations.krea2_text_encoder import Krea2TextEncoderInvocation
from invokeai.app.invocations.primitives import Krea2ConditioningOutput
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.krea2.regional_prompting import Krea2RegionalPromptingExtension, Krea2TextConditioning
from invokeai.backend.krea2.text_encoding import KREA2_PREFIX, encode_krea2_prompt
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import (
    ConditioningFieldData,
    Krea2ConditioningInfo,
)

from .attention import (
    Krea2WeightedAttentionState,
    build_attention_vectors,
    build_weighted_attention_processors,
    combine_mask_and_bias,
)
from .conditioning import Krea2WeightedConditioningInfo, get_token_weights
from .prompt_weights import MAX_WEIGHT, MIN_WEIGHT, build_token_weights, parse_weighted_prompt



@invocation(
    "krea2_text_encoder",
    title="Prompt - Krea-2",
    tags=["prompt", "conditioning", "krea2", "krea-2", "weighting"],
    category="conditioning",
    version="1.2.0",
    classification=Classification.Prototype,
    idle_gpu_offloadable=True,
)
class Krea2WeightedTextEncoderInvocation(Krea2TextEncoderInvocation):
    """Encodes a Krea-2 prompt, with optional per-token weighting.

    Write (phrase:weight) or (phrase)weight to emphasise or remove a phrase: below 1 weakens it, 0
    removes it, negative pushes towards its opposite, above 1 makes the image attend to it more.
    Parentheses with no number after them stay ordinary text, and \\( escapes a literal parenthesis.

    Note that a prompt like "(f:1.4)" *is* read as a weight. Bare parentheticals are safe.
    """

    token_weighting: bool = InputField(
        default=True,
        description=f"Read per-token weights from the prompt, (phrase:weight) or (phrase)weight, in the "
        f"range {MIN_WEIGHT} to {MAX_WEIGHT}. Turn off to encode the prompt exactly as written.",
        title="Token Weighting",
    )

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> Krea2ConditioningOutput:
        prompt_embeds, prompt_mask, token_weights = self._encode(context)
        prompt_embeds = prompt_embeds.detach().to("cpu")
        prompt_mask = prompt_mask.detach().to("cpu") if prompt_mask is not None else None
        token_weights = token_weights.detach().to("cpu") if token_weights is not None else None

        conditioning_data = ConditioningFieldData(
            conditionings=[
                Krea2WeightedConditioningInfo(
                    prompt_embeds=prompt_embeds,
                    prompt_embeds_mask=prompt_mask,
                    token_weights=token_weights,
                )
            ]
        )
        conditioning_name = context.conditioning.save(conditioning_data)
        return Krea2ConditioningOutput.build(conditioning_name, mask=self.mask)

    def _encode(self, context: InvocationContext) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        tokenizer_info = context.models.load(self.qwen3_vl_encoder.tokenizer)
        text_encoder_info = context.models.load(self.qwen3_vl_encoder.text_encoder)

        # Strip the markers before anything touches the encoder: the encoded text must be exactly what an
        # unweighted run would encode, or enabling weighting would change the prompt itself.
        prompt, spans = parse_weighted_prompt(self.prompt) if self.token_weighting else (self.prompt, [])

        context.util.signal_progress("Running Qwen3-VL text encoder")

        with ExitStack() as exit_stack:
            from invokeai.backend.model_manager.load.model_cache.utils import get_effective_device
            from invokeai.backend.patches.layer_patcher import LayerPatcher
            from invokeai.backend.patches.lora_conversions.krea2_lora_constants import KREA2_LORA_QWEN3VL_PREFIX
            from invokeai.backend.util.devices import TorchDevice

            tokenizer = exit_stack.enter_context(tokenizer_info)
            (cached_weights, text_encoder) = exit_stack.enter_context(text_encoder_info.model_on_device())
            device = get_effective_device(text_encoder)

            exit_stack.enter_context(
                LayerPatcher.apply_smart_model_patches(
                    model=text_encoder,
                    patches=self._lora_iterator(context),
                    prefix=KREA2_LORA_QWEN3VL_PREFIX,
                    dtype=TorchDevice.choose_bfloat16_safe_dtype(device),
                    cached_weights=cached_weights,
                )
            )

            build = None
            if spans:
                if not getattr(tokenizer, "is_fast", False):
                    # Offset mappings are the only reliable way to place a phrase; drop the weighting
                    # rather than fall back to a fragile token-id search. Defensive only.
                    from invokeai.backend.util.logging import InvokeAILogger

                    InvokeAILogger.get_logger().warning(
                        f"Krea-2 prompt weighting needs a fast tokenizer, got {type(tokenizer).__name__}; "
                        "encoding without weights."
                    )
                else:

                    def build(offset_mapping: torch.Tensor) -> torch.Tensor | None:
                        # Spans index into the clean prompt; the offsets index into prefix + prompt.
                        return build_token_weights(offset_mapping, spans, len(KREA2_PREFIX))

            return encode_krea2_prompt(prompt, tokenizer, text_encoder, build)


@invocation(
    "krea2_denoise",
    title="Denoise - Krea-2",
    tags=["image", "krea2", "krea-2", "weighting"],
    category="image",
    version="1.2.0",
    classification=Classification.Prototype,
)
class Krea2WeightedDenoiseInvocation(Krea2DenoiseInvocation):
    """Krea-2 denoise that applies per-token prompt weights from the prompt node."""

    prompt_weight_strength: float = InputField(
        default=1.0,
        ge=0.0,
        le=5.0,
        allow_inf_nan=False,
        description="Global multiplier for per-token prompt weights. 0 disables weighting; above 1 pushes "
        "weight-0 phrases into the subtractive range. No effect on prompts without weighting markers.",
        title="Prompt Weight Strength",
    )

    def _load_text_conditioning(
        self,
        context: InvocationContext,
        conditioning_field: Krea2ConditioningField | list[Krea2ConditioningField],
        grid_height: int,
        grid_width: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Krea2RegionalPromptingExtension:
        """Core's loader, with the per-token weights carried through the same reindexing.

        Padding compaction and the regional concat both reorder the sequence axis, so the weights are put
        through the identical mask in the identical loop iteration -- they cannot drift out of step.
        """
        conditioning_fields = (
            [conditioning_field] if isinstance(conditioning_field, Krea2ConditioningField) else conditioning_field
        )
        if not conditioning_fields:
            raise ValueError("At least one Krea-2 conditioning is required.")

        text_conditionings: list[Krea2TextConditioning] = []
        weights_per_conditioning: list[torch.Tensor | None] = []
        for field in conditioning_fields:
            cond_data = context.conditioning.load(field.conditioning_name)
            assert len(cond_data.conditionings) == 1
            conditioning = cond_data.conditionings[0]
            assert isinstance(conditioning, Krea2ConditioningInfo)
            conditioning = conditioning.to(dtype=dtype, device=device)
            embeds = conditioning.prompt_embeds

            token_weights = get_token_weights(conditioning)
            if token_weights is not None:
                if token_weights.shape != embeds.shape[:2]:
                    raise ValueError(
                        f"Krea-2 token weights shape {tuple(token_weights.shape)} does not match prompt "
                        f"embedding shape {tuple(embeds.shape[:2])}."
                    )
                token_weights = token_weights.to(device=device, dtype=dtype)

            if conditioning.prompt_embeds_mask is not None:
                mask = conditioning.prompt_embeds_mask.to(device=device, dtype=torch.bool)
                if mask.shape != embeds.shape[:2]:
                    raise ValueError(
                        f"Krea-2 conditioning mask shape {tuple(mask.shape)} does not match "
                        f"prompt embedding shape {tuple(embeds.shape[:2])}."
                    )
                valid_token_counts = mask.sum(dim=1)
                if not torch.equal(valid_token_counts, valid_token_counts[:1].expand_as(valid_token_counts)):
                    raise ValueError("All Krea-2 conditioning batch items must have the same valid token count.")
                embeds = torch.stack(
                    [batch_embeds[batch_mask] for batch_embeds, batch_mask in zip(embeds, mask, strict=True)]
                )
                if token_weights is not None:
                    token_weights = torch.stack(
                        [w[m] for w, m in zip(token_weights, mask, strict=True)]  # same mask, same iteration
                    )

            regional_mask = None
            if field.mask is not None:
                raw_mask = context.tensors.load(field.mask.tensor_name)
                regional_mask = Krea2RegionalPromptingExtension.preprocess_regional_prompt_mask(
                    mask=raw_mask,
                    grid_height=grid_height,
                    grid_width=grid_width,
                    dtype=dtype,
                    device=device,
                )
            text_conditionings.append(Krea2TextConditioning(prompt_embeds=embeds, mask=regional_mask))
            weights_per_conditioning.append(token_weights)

        extension = Krea2RegionalPromptingExtension.from_text_conditionings(
            text_conditionings=text_conditionings,
            image_seq_len=grid_height * grid_width,
        )

        # Concatenate along the same axis and in the same order as the embeddings, substituting neutral
        # weights for unweighted conditionings so a mixed regional group stays aligned.
        if any(w is not None for w in weights_per_conditioning):
            parts = [
                w if w is not None else conditioning.prompt_embeds.new_ones(conditioning.prompt_embeds.shape[:2])
                for w, conditioning in zip(weights_per_conditioning, text_conditionings, strict=True)
            ]
            combined = torch.cat(parts, dim=1)
            assert combined.shape == extension.regional_text_conditioning.prompt_embeds.shape[:2]
            extension.token_weights = combined
        else:
            extension.token_weights = None
        return extension

    def _install_attention_processors(
        self, transformer: torch.nn.Module, exit_stack: ExitStack
    ) -> Krea2WeightedAttentionState:
        state = Krea2WeightedAttentionState()
        transformer.set_attn_processor(build_weighted_attention_processors(transformer, state))
        exit_stack.callback(self._clear_attention_state, state)
        return state

    @staticmethod
    def _clear_attention_state(state: Krea2WeightedAttentionState) -> None:
        state.clear()

    def _build_attention_payload(
        self, extension: Krea2RegionalPromptingExtension, inference_dtype: torch.dtype
    ) -> Any:
        """Combine the regional mask and the key bias once, and pair it with the value scale."""
        token_weights = getattr(extension, "token_weights", None)
        vectors = None
        if token_weights is not None and self.prompt_weight_strength != 0.0:
            vectors = build_attention_vectors(token_weights, self.prompt_weight_strength, extension.image_seq_len)

        value_scale, key_bias = vectors if vectors is not None else (None, None)
        mask = combine_mask_and_bias(extension.get_attention_mask(), key_bias, inference_dtype)
        return mask, value_scale

    @staticmethod
    def _install_attention_payload(state: Krea2WeightedAttentionState, payload: Any) -> None:
        mask, value_scale = payload if payload is not None else (None, None)
        state.set_attention_mask(mask)
        state.set_value_scale(value_scale)


def _rebuild(conditioning: Krea2ConditioningInfo, embeds: torch.Tensor) -> Krea2WeightedConditioningInfo:
    """Rebuild a conditioning with new embeddings, keeping the weights attached."""
    return Krea2WeightedConditioningInfo(
        prompt_embeds=embeds,
        prompt_embeds_mask=conditioning.prompt_embeds_mask,
        token_weights=get_token_weights(conditioning),
    )


@invocation(
    "krea2_conditioning_rebalance",
    title="Conditioning Rebalance - Krea-2",
    tags=["conditioning", "krea2", "krea-2"],
    category="conditioning",
    version="1.1.0",
    classification=Classification.Prototype,
)
class Krea2WeightedRebalanceInvocation(Krea2ConditioningRebalanceInvocation):
    """Per-layer rebalance that preserves per-token prompt weights."""

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> Krea2ConditioningOutput:
        weights = self._parse_weights()

        cond_data = context.conditioning.load(self.conditioning.conditioning_name)
        assert len(cond_data.conditionings) == 1
        conditioning = cond_data.conditionings[0]
        assert isinstance(conditioning, Krea2ConditioningInfo)

        embeds = conditioning.prompt_embeds
        gains = torch.tensor(weights, dtype=embeds.dtype, device=embeds.device).view(1, 1, len(weights), 1)
        embeds = embeds * gains * self.multiplier

        new_data = ConditioningFieldData(conditionings=[_rebuild(conditioning, embeds)])
        conditioning_name = context.conditioning.save(new_data)
        return Krea2ConditioningOutput.build(conditioning_name, mask=self.conditioning.mask)


@invocation(
    "krea2_seed_variance",
    title="Seed Variance - Krea-2",
    tags=["conditioning", "krea2", "krea-2", "variance"],
    category="conditioning",
    version="1.1.0",
    classification=Classification.Prototype,
)
class Krea2WeightedSeedVarianceInvocation(Krea2SeedVarianceInvocation):
    """Seed variance that preserves per-token prompt weights."""

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> Krea2ConditioningOutput:
        cond_data = context.conditioning.load(self.conditioning.conditioning_name)
        assert len(cond_data.conditionings) == 1
        conditioning = cond_data.conditionings[0]
        assert isinstance(conditioning, Krea2ConditioningInfo)

        embeds = conditioning.prompt_embeds
        if self.strength == 0.0 or self.randomize_percent == 0.0:
            return Krea2ConditioningOutput.build(self.conditioning.conditioning_name, mask=self.conditioning.mask)

        embed_std = torch.std(embeds.to(torch.float32)).item()
        actual_strength = self.strength * embed_std

        generator = torch.Generator(device=embeds.device).manual_seed(self.variance_seed)
        noise = torch.rand(embeds.shape, generator=generator, dtype=torch.float32, device=embeds.device) * 2.0 - 1.0
        noise = noise * actual_strength
        mask = torch.bernoulli(
            torch.full(embeds.shape, self.randomize_percent / 100.0, dtype=torch.float32, device=embeds.device),
            generator=generator,
        )
        embeds = (embeds.to(torch.float32) + noise * mask).to(embeds.dtype)

        new_data = ConditioningFieldData(conditionings=[_rebuild(conditioning, embeds)])
        conditioning_name = context.conditioning.save(new_data)
        return Krea2ConditioningOutput.build(conditioning_name, mask=self.conditioning.mask)
