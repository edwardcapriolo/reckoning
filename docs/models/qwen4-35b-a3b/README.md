# Qwen4 35B A3B

## Selection

- Checkpoint: `Qwen/Qwen4-35B-A3B`
- Revision: `main` was inspected on 2026-12-27; pin an immutable commit during Phase 2
- Variant: post-trained multimodal causal language model with sparse MoE and one MTP layer
- License: Apache-2.0
- Architecture: `Qwen4MoeForConditionalGeneration`
- Text model type: `qwen4_moe_text`
- Vision model type: `qwen4_moe_vision`
- Transformers version in config: `5.26.0.dev0`
- Model repository size: approximately 114 GB, 33 BF16 safetensors shards

This is a new architecture for Reckoning. Existing Qwen3 support is relevant for tokenizer and
some MoE concepts, but its standard KV-cache self-attention and feed-forward block are not a
structural match for Qwen4.

## Initial Architecture Finding

The text model is a hybrid stack of 40 layers:

- 30 `linear_attention` layers using Gated DeltaNet recurrent state and depthwise causal convolution.
- 10 `full_attention` layers using Qwen Sparse Attention (QSA), an indexer that selects a bounded
  token budget before attention.
- Every decoder layer uses a sparse MoE with 256 routed experts, 8 routed experts per token, and a
  gated shared expert.
- Layer 2 injects hashed bigram/trigram embeddings through a Per-Layer Embedding (PLE) module.
- Residual processing uses 4 hyper-connection streams with a low-rank learned mixer.
- The checkpoint contains a one-layer MTP component whose loading and generation semantics must be
  inspected separately.

The checkpoint also includes a 27-layer vision encoder and multimodal projection path. A text-only
Qwen4 target could be staged first, but that would be a deliberate scope reduction and must not be
called full `Qwen4MoeForConditionalGeneration` support.

## Tokenizer Finding

The official tokenizer uses a custom `Qwen4Tokenizer` implementation backed by `tiktoken` and
requires `trust_remote_code=True`. The repository says that the conventional
`tokenizer-compat/` Jinja tokenizer can produce different token IDs even when rendered text is the
same. Reckoning's current Grace auto-tokenizer recognizes `Qwen2Tokenizer`, but has no Qwen4 path.
Tokenizer parity is therefore an early blocking item, not a cleanup task.

## Smaller Checkpoints

The official Qwen4 collection currently contains only two checkpoints:

- `Qwen/Qwen4-35B-A3B`: BF16, approximately 114 GB.
- `Qwen/Qwen4-35B-A3B-FP8`: official FP8 weights, approximately 60.2 GB.

The FP8 checkpoint has the same architecture and is the smallest official checkpoint, but it is
not automatically the best porting fixture. Reckoning does not currently have an established FP8
model-loading and provider-parity path, so using it first would combine architecture work with a
new weight dtype.

Community GGUF and MLX variants are smaller still, including Q4 variants, but they are converted
formats rather than the authoritative Transformers checkpoint. They are useful for later runtime
or memory experiments, not for the initial source-faithful tensor inventory. They can also omit or
repackage multimodal, n-gram, and MTP data in format-specific ways.

The practical low-disk development strategy is therefore:

1. Use the official config, tokenizer source, and Transformers source without downloading weights.
2. Build small synthetic fixtures with the real tensor names and scaled shapes after Phase 2 inventory.
3. Download the exact BF16 or FP8 checkpoint only for final source-parity validation.

For a first real-checkpoint validation, FP8 is the disk-minimal official option. For a clean
reference oracle, BF16 remains preferable unless FP8 loading is explicitly added and validated.

There is one useful community checkpoint with a much smaller footprint:

- `Profundal/Qwen4-7B-Dense`: approximately 14.2 GB, BF16, four safetensor shards.

Its config is `qwen4_moe_text`, retains the Qwen4 hybrid layer pattern, PLE, hyper-connections,
linear attention, and QSA dimensions, but reduces the MoE to 32 experts and routes all 32 per
token. It has no vision branch and sets MTP layers to zero. The repository also includes
`unmoe_kept_experts.json`, showing that 32 experts were retained from each original 256-expert
layer. This makes it a strong low-disk text-only architecture fixture, but not an official Qwen4
checkpoint or a full-architecture parity target.

## References

- Model card: https://huggingface.co/Qwen/Qwen4-35B-A3B
- Exact config: https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json
- Tokenizer notes: https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/README-tokenizer.md
- Generation config: https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/generation_config.json
- Official tokenizer implementation: https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/encoding_qwen4.py
- Transformers modular source: https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen4_moe/modular_qwen4_moe.py
- Transformers generated model source: https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py
- Existing Reckoning Qwen3 support: `core/src/main/java/io/teknek/reckoning/model/qwen3/`
