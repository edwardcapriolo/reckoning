# Phase 2: File, Config, And Weight Inventory

## Status

Complete for operator review. No production Qwen4 model code or integration test has been added in
this phase.

## Selected Development Checkpoint

- Repository: `Profundal/Qwen4-7B-Dense`
- Revision: `90aa749001d73918cfc10ee185d291a4daa1d029`
- Retrieved metadata: 2026-12-27
- Architecture: `Qwen4MoeForCausalLM`
- Model type: `qwen4_moe_text`
- Parameters: `7,079,490,691` total, including 35 integer tensors
- Weight dtype: BF16
- Weight size: `14,158,981,382` bytes according to `model.safetensors.index.json`
- Shards: four safetensors files
- Vision weights: absent
- MTP layers: zero

## Repository Files

The pinned repository contains:

- `config.json`
- `generation_config.json`
- `model.safetensors.index.json`
- `model-00001-of-00004.safetensors`
- `model-00002-of-00004.safetensors`
- `model-00003-of-00004.safetensors`
- `model-00004-of-00004.safetensors`
- `tokenizer.json`
- `tokenizer_config.json`
- `vocab.json`
- `merges.txt`
- `chat_template.jinja`
- `unmoe_kept_experts.json`
- `LICENSE`

There is no official `encoding_qwen4.py`, `tiktoken.model`, processor config, or vision config in
this repository. Its tokenizer is the conventional `TokenizersBackend` compatibility path rather
than the official Qwen4 tokenizer implementation.

## Config Inventory

The development checkpoint retains the 40-layer Qwen4 text structure:

- Hidden size `2048`, vocabulary `248320`, context `1048576`.
- 16 full-attention heads, 2 KV heads, head dimension `256`.
- 16 linear-attention key heads and 32 value heads, both with dimension `128`.
- Layer pattern of three `linear_attention` layers followed by one `full_attention` layer.
- PLE at layer id `[2]`, trigram features, 8 heads per n-gram, and a reduced n-gram base vocabulary
  of `120000`.
- Hyper-connections with 4 streams and rank `256`.
- 32 experts, all 32 selected per token, routed and shared intermediate size `512`.
- `split_ngram_parts` is `4` rather than the official checkpoint's `128`.
- `mtp_num_hidden_layers` and `num_mtp_layers` are `0`.
- `tie_word_embeddings` is `false`.

The model is therefore a useful real-weight text fixture, but its reduced expert and n-gram
configuration must be represented explicitly in the target config. It must not be silently treated
as the official 256-expert model.

## Tensor Naming Inventory

The index confirms these tensor families. Shapes and exact dtype metadata must be asserted by the
Java inventory test in the next phase rather than inferred from names alone.

### Root tensors

- `model.embed_tokens.weight`
- `lm_head.weight`
- `model.hyper_connection_mixer.hc_norm.weight`
- `model.hyper_connection_mixer.input_mix_weight_up.weight`
- `model.hyper_connection_mixer.input_mix_weight_down.weight`

### Linear attention

- `model.layers.{i}.linear_attn.in_proj_qkv.weight`
- `model.layers.{i}.linear_attn.in_proj_z.weight`
- `model.layers.{i}.linear_attn.in_proj_a.weight`
- `model.layers.{i}.linear_attn.in_proj_b.weight`
- `model.layers.{i}.linear_attn.out_proj.weight`
- `model.layers.{i}.linear_attn.conv1d.weight`
- `model.layers.{i}.linear_attn.A_log`
- `model.layers.{i}.linear_attn.dt_bias`
- `model.layers.{i}.linear_attn.norm.weight`

The `a` and `b` projections, recurrent `A_log`/`dt_bias`, convolution, and gated norm establish
that this path cannot use the existing KV-only attention abstraction.

### Full attention and QSA indexer

- `model.layers.{i}.self_attn.q_proj.weight`
- `model.layers.{i}.self_attn.k_proj.weight`
- `model.layers.{i}.self_attn.v_proj.weight`
- `model.layers.{i}.self_attn.o_proj.weight`
- `model.layers.{i}.self_attn.q_norm.weight`
- `model.layers.{i}.self_attn.k_norm.weight`
- `model.layers.{i}.self_attn.indexer.index_qk_proj.weight`
- `model.layers.{i}.self_attn.indexer.q_layernorm.weight`
- `model.layers.{i}.self_attn.indexer.k_layernorm.weight`

Full-attention layers use QSA indexer weights in addition to the ordinary attention projections.

### Hyper-connections

- `model.layers.{i}.attn_hyper_connection.hc_norm.weight`
- `model.layers.{i}.attn_hyper_connection.input_mix_weight_up.weight`
- `model.layers.{i}.attn_hyper_connection.input_mix_weight_down.weight`
- `model.layers.{i}.attn_hyper_connection.block_inject_weight.weight`
- `model.layers.{i}.mlp_hyper_connection.hc_norm.weight`
- `model.layers.{i}.mlp_hyper_connection.input_mix_weight_up.weight`
- `model.layers.{i}.mlp_hyper_connection.input_mix_weight_down.weight`
- `model.layers.{i}.mlp_hyper_connection.block_inject_weight.weight`

### MoE and shared expert

- `model.layers.{i}.mlp.gate.weight`
- `model.layers.{i}.mlp.experts.gate_up_proj`
- `model.layers.{i}.mlp.experts.down_proj`
- `model.layers.{i}.mlp.shared_expert.gate_proj.weight`
- `model.layers.{i}.mlp.shared_expert.up_proj.weight`
- `model.layers.{i}.mlp.shared_expert.down_proj.weight`
- `model.layers.{i}.mlp.shared_expert_gate.weight`

The expert tensors are packed 3D tensors, unlike the existing Qwen3 implementation's one tensor per
expert naming convention. `unmoe_kept_experts.json` records the original 256-expert IDs retained for
each of the 40 layers; that mapping is metadata for provenance and must not be ignored when comparing
against the source checkpoint.

### PLE

- `model.layers.{i}.ple.key_proj.weight`
- `model.layers.{i}.ple.value_proj.weight`
- `model.layers.{i}.ple.norm_key.weight`
- `model.layers.{i}.ple.norm_query.weight`
- `model.layers.{i}.ple.norm_conv.weight`
- `model.layers.{i}.ple.conv1d.weight`
- `model.layers.{i}.ple.ple_embedding.layer_multipliers`
- Additional n-gram embedding tensors must be enumerated by the Java inventory because their names
  and sharding are not safely recoverable from the truncated remote index output.

## Loader Compatibility Assessment

The existing Qwen3 path is incompatible in four independently blocking ways:

1. `AutoModelForCausaLm` has no `QWEN4_MOE_TEXT` dispatch.
2. `Qwen3MoeConfig` does not model linear-attention, QSA, hyper-connection, PLE, or packed experts.
3. `Qwen3MoeModel` expects `self_attn.q_proj/k_proj/v_proj/o_proj` in every layer and a conventional
   dense or per-expert MLP path.
4. The current tokenizer auto-dispatch has no `TokenizersBackend` Qwen4 compatibility entry.

The first integration test should therefore verify acquisition, config parsing, tokenizer loading,
and an intentional unsupported-architecture failure before model execution is implemented. After
the config and tokenizer classes exist, the next gate should load the real checkpoint and assert
representative tensor shapes for one linear-attention layer, one full-attention/QSA layer, one PLE
layer, one hyper-connection, and one packed expert tensor.

## Proposed Next Step After Approval

Add the Java config and metadata inventory test using this pinned repository. Add synthetic fixtures
with the same tensor names and scaled versions of the above shapes, then build characterization tests
for the linear-attention state update, QSA indexer, packed expert routing, hyper-connections, and PLE
hashing before attempting full generation.
