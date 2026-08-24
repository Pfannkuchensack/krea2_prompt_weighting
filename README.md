# Krea-2 Prompt Weighting

Per-token prompt weighting for Krea-2 in InvokeAI. Emphasise or remove individual phrases:

```
a portrait photo of a woman with long (blonde:0) hair
a wooden table with (a red apple:-1) and (a blue ceramic cup:2)
```

![Weight sweep](docs/weight-sweep.jpg)

*One phrase reweighted, everything else held fixed — same prompt, same seed, same Krea-2-Turbo
checkpoint. The apple survives at `0.5` and dominates at `1.8`; from `0` downwards it is gone and the
scene recomposes around what is left.*

Three notations work, so prompts carry over from ComfyUI/A1111 and from InvokeAI's Stable Diffusion
prompt boxes alike:

| Form | Example | Weight | Where it comes from |
|---|---|---|---|
| explicit, colon | `(red scarf:1.8)` | `1.8` | ComfyUI / A1111 |
| explicit, trailing | `(red scarf)1.8` | `1.8` | [compel](https://github.com/damian0815/compel) |
| `+` / `-` runs | `scarf+`, `(red scarf)++`, `scarf--` | `1.1ⁿ` / `0.9ⁿ` | compel |

InvokeAI's SD1/SDXL prompt weighting *is* compel (an MIT-licensed library by Damian Stewart) — there is
no separate InvokeAI syntax. The `+`/`-` and trailing-number forms here match it exactly: same bases,
same repetition semantics, and the same word-boundary rule, so hyphenated prose like `sun-drenched`,
`close-up` and `state-of-the-art` is left alone. Only a run of `+`/`-` that *ends* a word is an operator.

The syntax is reimplemented rather than delegated to compel, and not for licensing reasons — MIT into
GPL would have been fine. compel's parser collapses newlines and repeated spaces, which would silently
alter the unweighted text of Krea-2's long natural-language prompts.

It cannot reach the interesting range though: `-` only approaches 0 and never goes negative. Use
`(phrase:0)` to remove a concept and `(phrase:-1)` to invert it.

## Why this is a separate pack

The mechanism is derived from the **GPL-3.0** [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes)
`Krea2PromptWeight` node by **kijai**. InvokeAI itself is Apache-2.0, and GPL code cannot be
relicensed into an Apache project — that direction is not permitted. Shipping this separately under
GPL-3.0 keeps both licenses intact.

Specifically derived from kijai's node: the attention-level mechanism (scale the value vector below
weight 1, add a pre-softmax key bias above it) and the coefficient mapping. The parser, the
offset-mapping token localisation, the plumbing through padding compaction and regional prompting, and
the per-CFG-pass application are original work.

## What it does

Weighting cannot be done in embedding space on Krea-2: Qwen3-VL is a causal LLM and the transformer
projects 12 tapped layers down to 1 before they reach the image stream, so scaling hidden states the
way compel scales CLIP embeddings does nothing. The effect has to happen in the denoiser's attention.

| Weight | Effect |
|---|---|
| `1` | neutral (default) |
| `0.5` | weakened |
| `0` | **removes** the concept |
| `-1` | pushes towards the **opposite** (measured: young → old, blonde → black) |
| below `-1` | diminishing returns; for discrete objects it mostly perturbs the rest of the scene |
| `1.8` | emphasised |

Weights are independent, so several phrases can move in opposite directions in one prompt:

![Two weights at once](docs/combined-weights.jpg)

Styles respond too, though more gradually than objects — here only `an oil painting` is weighted,
while `thick impasto brushstrokes` stays neutral and keeps the result painterly:

![Style weighting](docs/style-weighting.jpg)

`Prompt Weight Strength` on the denoise node scales the whole effect. `0` disables it entirely.
Above `1` it pushes weight-0 phrases into the subtractive range — `(x:0)` at strength 2 is exactly
`(x:-1)` at strength 1.

Weights are clamped to `[-2, 3]`; anything outside is left as literal text.

## Syntax notes

- Parentheses **not** followed by a weight are ordinary prose and stay untouched:
  `a red apple (a rare heirloom variety)` is unaffected.

  ![Literal parentheses](docs/literal-parentheses.jpg)

  *Identical by design: with `Token Weighting` off and on, the same prompt yields the same image.*
- `\(` and `\)` escape literal parentheses.
- Newlines and repeated spaces are preserved byte-for-byte. (compel's parser collapses them, which is
  one reason this pack does not reuse it.)
- `(cat)-1` means weight −1 here. compel reads it as `(cat)-` plus a literal `1`; the explicit form wins
  because it is the one that reaches the subtractive range.
- Weights outside `[-2, 3]` are emitted as literal text rather than clamped, so `(scale: 1:200)` in
  prose stays prose and `cat++++++++++++` does not become a huge attention bias.
- **Caveats:** `(f:1.4)` *is* read as a weight on "f", and `C++` is read as `C` with weight 1.21 —
  compel does the same. Escape as `\(f:1.4\)` / `C\+\+` if you meant them literally.

## It overrides core nodes

This pack registers under the core type ids for `krea2_text_encoder`, `krea2_denoise`,
`krea2_conditioning_rebalance` and `krea2_seed_variance`, so weighting works in Generate, Canvas and
the workflow editor alike. InvokeAI logs `Overriding core node "..."` for each on startup.

Consequences worth knowing:

- Your existing Krea-2 graphs run this pack's implementation while it is installed. Remove the pack
  directory to get the core behaviour back.
- Upstream fixes to those core nodes are shadowed until this pack is updated to match.
- Rebalance and seed-variance are overridden only so they stop dropping the weights; their behaviour is
  otherwise identical to core.

`Token Weighting` on the prompt node defaults to **on** — installing the pack is the opt-in. Turn it off
per node to encode a prompt exactly as written.

## Requirements

Needs a core build with the Krea-2 extension seams (`_install_attention_processors`,
`_build_attention_payload`, `_install_attention_payload` on the denoise node, and
`invokeai.backend.krea2.text_encoding.encode_krea2_prompt`).

## License

GPL-3.0. See `LICENSE`. Original mechanism © kijai, ComfyUI-KJNodes.
