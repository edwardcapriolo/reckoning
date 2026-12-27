# Qwen4-35B-A3B Configuration Field Analysis

Source: `https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json` inspected 2026-12-27.
The checkpoint has a top-level multimodal config containing `text_config` and `vision_config`.

## Top-Level Fields

| Field | Value | Reckoning status | Required behavior |
|---|---:|---|---|
| `architectures` | `Qwen4MoeForConditionalGeneration` | blocking | Select multimodal conditional-generation root |
| `image_token_id` | `248056` | new | Replace image placeholder during multimodal merge |
| `video_token_id` | `248057` | new | Replace video placeholder during multimodal merge |
| `vision_start_token_id` | `248053` | new | Mark vision input span |
| `vision_end_token_id` | `248054` | new | End vision input span |
| `language_model_only` | `false` | new | Do not assume text-only checkpoint |
| `model_type` | `qwen4_moe` | blocking | Add explicit loader dispatch |
| `text_config` | object | blocking | Construct Qwen4 text runtime |
| `vision_config` | object | new | Construct vision encoder and projector |
| `tie_word_embeddings` | `false` | understood | Separate output head from token embedding |
| `transformers_version` | `5.26.0.dev0` | understood | Record source revision; not runtime behavior |

## Text Configuration Fields

| Field | Value | Reckoning status | Required behavior |
|---|---:|---|---|
| `model_type` | `qwen4_moe_text` | blocking | Text model dispatch |
| `hidden_size` | `2048` | understood | Residual width |
| `num_hidden_layers` | `40` | understood | Decoder depth |
| `num_attention_heads` | `16` | understood | Full-attention query heads |
| `num_key_value_heads` | `2` | understood | Full-attention KV heads |
| `head_dim` | `256` | understood | Full-attention head width |
| `vocab_size` | `248320` | understood | Token embedding/output width |
| `max_position_embeddings` | `1048576` | new | Long-context positions and cache bounds |
| `hidden_act` | `silu` | understood | Dense and expert activation |
| `rms_norm_eps` | `1e-6` | understood | RMS normalization |
| `attention_dropout` | `0.0` | understood | Inference attention dropout |
| `attention_bias` | `false` | understood | Projection bias absence |
| `initializer_range` | `0.02` | understood | Initialization only |
| `dtype` | `bfloat16` | understood | Model storage/working dtype |
| `bos_token_id` | `248044` | understood | Tokenizer/generation boundary |
| `eos_token_id` | `248044` | needs investigation | Qwen4 tokenizer also uses `248046`; preserve both source semantics |
| `pad_token_id` | `null` | needs investigation | Padding behavior in packed/multimodal inputs |
| `tie_word_embeddings` | `false` | understood | Untied LM head |
| `rope_parameters` | object | blocking | Full-attention RoPE and multimodal position handling |
| `rope_parameters.rope_type` | `default` | understood | Default inverse-frequency construction |
| `rope_parameters.rope_theta` | `10000000` | understood | Full-attention RoPE base |
| `rope_parameters.partial_rotary_factor` | `0.25` | blocking | Rotate only 64 of 256 head dimensions |
| `rope_parameters.mrope_interleaved` | `true` | new | Multimodal/3-axis position layout |
| `rope_parameters.mrope_section` | `[11, 11, 10]` | new | Multimodal rotary sections |
| `partial_rotary_factor` | `0.25` | blocking | Duplicate config compatibility field |
| `layer_types` | 40-item pattern | blocking | Select linear vs full attention per layer |
| `full_attention_interval` | `4` | understood | Pattern metadata; verify source uses explicit layer types |
| `linear_conv_kernel_dim` | `4` | blocking | Gated DeltaNet causal depthwise convolution |
| `linear_key_head_dim` | `128` | blocking | Linear attention recurrent key width |
| `linear_value_head_dim` | `128` | blocking | Linear attention value width |
| `linear_num_key_heads` | `16` | blocking | Linear attention key heads |
| `linear_num_value_heads` | `32` | blocking | Linear attention value heads |
| `output_gate_type` | `sigmoid` | blocking | Gated DeltaNet output gate |
| `mamba_ssm_dtype` | `float32` | needs investigation | Confirm whether this applies to Qwen4 runtime state |
| `num_experts` | `256` | blocking | Routed expert count |
| `num_experts_per_tok` | `8` | blocking | Top-k routing |
| `moe_intermediate_size` | `512` | understood | Routed expert width |
| `shared_expert_intermediate_size` | `512` | blocking | Additional shared expert |
| `router_aux_loss_coef` | `0.001` | understood | Training loss only unless output requested |
| `output_router_logits` | `false` | understood | Router output exposure |
| `norm_topk_prob` | absent | needs investigation | Confirm default in Qwen4 source |
| `decoder_sparse_step` | absent | needs investigation | Confirm Qwen4 layer routing rule; likely all layers sparse |
| `mlp_only_layers` | absent | needs investigation | Confirm no dense exceptions |
| `hc_count` | `4` | blocking | Hyper-connection stream count |
| `hc_lowrank` | `256` | blocking | Hyper-connection low-rank mixer |
| `ple_layer_ids` | `[2]` | blocking | PLE injection layer; source uses one-indexed ids |
| `ple_embed_dim` | `2048` | blocking | PLE embedding projection width |
| `ple_conv_kernel_size` | `4` | blocking | PLE dilated depthwise convolution |
| `ngram_size` | `3` | blocking | Trigram feature history |
| `heads_per_ngram` | `8` | blocking | Hashed embedding heads per n-gram |
| `ngram_vocab_size_base` | `10000000` | blocking | Prime-sized hash tables |
| `make_ngram_vocab_size_divisible_by` | `512` | blocking | Padded combined embedding size |
| `split_ngram_parts` | `128` | blocking | Sharded n-gram weight reconstruction |
| `ngram_vocab_size_base` | `10000000` | blocking | Hash table sizing |
| `indexer_n_heads` | `4` | blocking | QSA indexer query heads |
| `indexer_kv_heads` | `1` | blocking | QSA indexer key heads |
| `indexer_head_dim` | `128` | blocking | QSA indexer width |
| `indexer_budget` | `2048` | blocking | Maximum selected tokens |
| `indexer_compress_ratio` | `4` | blocking | Compressed index block width |
| `use_cache` | `true` | blocking | Hybrid recurrent/KV cache behavior |
| `mtp` | object | blocking | MTP architecture and generation path |
| `mtp.hybrid` | `true` | needs investigation | MTP attention/cache mode |
| `mtp.layer_types` | `[full_attention]` | needs investigation | MTP layer attention type |
| `mtp.mtp_use_hidden_state_from_layer` | `null` | needs investigation | Hidden-state tap point |
| `mtp.num_hidden_layers` | `1` | blocking | MTP depth |
| `mtp.rope_theta` | `10000000` | needs investigation | MTP positional encoding |
| `mtp_num_hidden_layers` | `1` | blocking | Compatibility MTP depth field |
| `mtp_use_dedicated_embeddings` | `false` | needs investigation | MTP embedding sharing |
| `indexer_budget` | `2048` | blocking | QSA selection budget |
| `ple_layer_ids` | `[2]` | blocking | PLE placement |
| `seed` | absent | needs investigation | Source default is used for deterministic n-gram hash multipliers |

## Vision Configuration Fields

| Field | Value | Reckoning status | Required behavior |
|---|---:|---|---|
| `model_type` | `qwen4_moe_vision` | blocking for multimodal scope | Vision model dispatch |
| `depth` | `27` | new | Vision transformer depth |
| `hidden_size` | `1152` | new | Vision encoder width |
| `intermediate_size` | `4304` | new | Vision MLP width |
| `num_heads` | `16` | new | Vision attention heads |
| `in_channels` | `3` | understood | RGB image input |
| `patch_size` | `16` | new | Spatial patch extraction |
| `temporal_patch_size` | `2` | new | Video temporal patch extraction |
| `spatial_merge_size` | `2` | new | Spatial token merge |
| `num_position_embeddings` | `2304` | new | Vision position table |
| `hidden_act` | `gelu_pytorch_tanh` | new | Vision MLP activation |
| `initializer_range` | `0.02` | understood | Initialization only |
| `out_hidden_size` | `2048` | new | Project vision states to text width |
| `deepstack_visual_indexes` | `[]` | needs investigation | Optional intermediate visual feature injection |

## Phase 1 Assessment

The fields marked `blocking` require source and checkpoint evidence before a Qwen4 config class can
be considered complete. In particular, mapping the config onto `Qwen3Config` would silently discard
the model's defining execution paths and is rejected.
