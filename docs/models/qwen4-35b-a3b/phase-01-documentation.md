# Phase 1: Documentation And Model Selection

## Status

Complete for operator review. Phase 2 is not started.

## Selected Checkpoint

`Qwen/Qwen4-35B-A3B`

This is the requested official checkpoint. It is an Apache-2.0, post-trained multimodal model with
35B total parameters and approximately 3B activated language-model parameters. The model card
describes a native 1,048,576-token context window, 20B n-gram embedding parameters, and a 2B MTP
component. The repository currently contains 33 BF16 safetensor shards totaling approximately 114
GB.

The repository's latest history includes an MTP weight update while the main model weights remain
unchanged. Phase 2 must pin the exact commit and inventory the index rather than treating `main` as
an immutable artifact.

## Config Summary

- Top-level architecture: `Qwen4MoeForConditionalGeneration`
- Top-level model type: `qwen4_moe`
- Text model type: `qwen4_moe_text`
- Vision model type: `qwen4_moe_vision`
- Text layers: `40`
- Text hidden size: `2048`
- Text vocabulary: `248320`
- Text context: `1048576`
- Text attention heads: `16`; KV heads: `2`; head dimension: `256`
- Text MoE: `256` experts, `8` routed experts per token, `512` routed and shared-expert intermediate size
- Linear attention: 16 key heads, 32 value heads, 128-dimensional key/value heads
- QSA indexer: 4 query heads, 1 KV head, 128-dimensional indexer heads, 2048-token budget, compression ratio 4
- Layer pattern: three linear-attention layers followed by one full-attention layer, repeated 10 times
- PLE: layer id `[2]`, n-gram size `3`, 8 heads per n-gram, 10,000,000 base hash vocabulary
- Hyper-connections: 4 residual streams, low-rank size `256`
- Vision encoder: 27 layers, hidden size `1152`, output size `2048`, patch size `16`
- MTP: one layer, hybrid mode, full-attention layer type in the checkpoint config

## Existing Support Comparison

Reckoning currently dispatches `qwen3_moe` to `Qwen3MoeConfig` and `Qwen3MoeModel` in
`AutoModelForCausaLm`. That implementation loads ordinary Q/K/V/O projections, Q/K RMSNorm, dense
or routed SwiGLU blocks, and a KV cache. Qwen4 requires new model dispatch and new runtime state for
linear-attention recurrent matrices, convolution states, QSA index selection, PLE n-gram state,
hyper-connections, shared experts, and likely multimodal inputs.

## Blocking Unknowns

- Exact Qwen4 tensor names, shapes, and layouts from `model.safetensors.index.json`.
- Full source behavior for QSA indexing, hyper-connections, PLE, MTP, and multimodal merging.
- Whether the first target is text-only causal generation or full conditional generation with vision.
- How to represent recurrent and convolution cache state in Reckoning's request-local cache.
- Whether the current tensor providers have scalable kernels for gated delta-rule recurrence and QSA.
- Whether the official `Qwen4Tokenizer` can be faithfully supported without adding `tiktoken` semantics
  or whether the compatibility tokenizer is an acceptable explicitly non-parity fallback.
- Exact chat-template reasoning and tool-call parsing behavior, including `reasoning_effort` and
  `preserve_thinking`.
- MTP use during generation and whether it can initially be loaded but disabled.

## Source Material Reviewed

- Official model card and repository file listing.
- Exact `config.json`, `generation_config.json`, `tokenizer_config.json`, and `README-tokenizer.md`.
- Official `encoding_qwen4.py` tokenizer reference.
- Hugging Face Transformers `qwen4_moe` modular and generated modeling sources.
- Reckoning README, root POM, core POM, Qwen3 model/config/MoE implementation, and Grace tokenizer dispatch.

## Proposed Next Step After Approval

Run Phase 2 inventory against the exact checkpoint using a Java loader utility or test: pin the
checkpoint revision, inventory all repository files and tensor metadata, and record representative
tensor names for every new subsystem. Do not write Qwen4 production model code before that inventory
and the source-test matrix exist.

## Disk-Size Decision

The official collection currently exposes no smaller-parameter Qwen4 checkpoint. The BF16 model is
approximately 114 GB; the official FP8 model is approximately 60.2 GB and preserves the same
architecture. Community GGUF/MLX quantizations are smaller, but they are converted formats and are
not suitable as the initial Transformers-faithful source artifact.

A community BF16 checkpoint, `Profundal/Qwen4-7B-Dense`, is approximately 14.2 GB across four
safetensor shards. It preserves the hybrid Qwen4 text block structure and PLE, but is an
unofficial text-only expert-pruned/densified variant: 32 retained experts per layer, all 32 routed,
no vision config, and no MTP layers. It is suitable for low-disk subsystem and text-only integration
work, but its outputs cannot serve as official Qwen4-35B-A3B parity evidence.

For implementation mechanics, use synthetic fixtures whose names and scaled shapes are derived from
the exact Phase 2 tensor inventory. Reserve the full checkpoint for final validation. If a real
checkpoint is needed before FP8 support exists, use BF16 despite its disk cost.

## Port Gate

No red integration test has been added yet. The first gate should be a deliberately failing loader
test that acquires the exact checkpoint and reports its `qwen4_moe` model type, rather than silently
mapping it to Qwen3.
