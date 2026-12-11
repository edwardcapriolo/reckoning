# Phase 6: Source-Matched Head-Major Q/K/V Views

## Status

Blocked for operator review. The head-major implementation compiles and uncached synthetic checks pass, but a new cached-prefix parity assertion fails. Production code is unchanged since that failure was found.

## Source Layout

Behavioral authority: `modeling_spark.py` at the selected checkpoint revision `0e60633b345b19ba9f56ed1fda197acd271e8546` (Transformers 4.57.1). The model file in the derived JQ4 checkpoint was also inspected; it retains the same attention layout.

The source attention forward does:

```text
qkv = q_k_v_proj(hidden_states)                    # [B,S,Q+2*KV]
q, k, v = split(qkv)
q = q.view(B,S,Hq,D).transpose(1,2)                # [B,Hq,S,D]
k = k.view(B,S,Hkv,D).transpose(1,2)              # [B,Hkv,S,D]
v = v.view(B,S,Hkv,D).transpose(1,2)              # [B,Hkv,S,D]
q, k = apply_rotary_pos_emb(q, k)
k, v = past_key_values.update(k, v, ...)
attn_output = eager_attention_forward(q, k, v)     # GQA repeats KV heads logically
attn_output = attn_output.transpose(1,2).contiguous().view(B,S,-1)
attn_output = out_proj(attn_output)
```

Source helper `repeat_kv` groups each KV head across its query-head group. The target already computes this mapping as `kvHead = queryHead / (queryHeads / kvHeads)` rather than materializing repeated K/V data.

## Target Mapping

| Source operation | Target implementation |
| --- | --- |
| Split fused Q/K/V columns | `Spark2_5AttentionLayout.splitQkv` creates three parent-retaining row-window views. |
| Reshape `[S,H*D]` into `[S,H,D]` | `Lighter.view(new ReshapeView(...))` without moving payload data. |
| Transpose sequence and head axes | `Lighter.view(new TransposeView(...))`, yielding rank-3 `[H,S,D]` views for the current flattened single-batch TensorRef interface. |
| Apply RoPE to Q/K per head | `Spark2_5Rope.applyHeadMajor` obtains each `[S,D]` head view and runs the existing source-matched rotation. |
| Score and value operations | `PackedBlockAttention2` accepts either legacy rank-2 flattened inputs or rank-3 head-major views; the Spark path passes head-major Q/K/V. |
| Cache write storage | KVCache2 remains token-row-major `[S,Hkv*D]`; `Split` retains the original row-major K/V views for row writes. This is a storage-layout adaptation, not a change to values or positions. |
| Merge heads for output projection | The attention kernel writes each head to its final `[S,Hq*D]` output column range, equivalent to the source transpose-plus-contiguous merge. |

For the current generation path, TensorRef presents hidden states as flattened rows and SparkPromptIT uses batch size one. The target head-major view is therefore `[H,S,D]`, equivalent to removing the leading singleton batch axis from the source `[1,H,S,D]`. General multi-batch Spark attention is not established by this change.

## Focused Evidence

Baseline command before the layout change:

```bash
MAVEN_OPTS="-XX:TieredStopAtLevel=1 -Djansi.tmpdir=/ai-code/del2/target" \
mvn -t /tmp/opencode/toolchains-core.xml -pl core -am \
  -Dtest=Spark2_5AttentionLayoutTest,Spark2_5RopeTest,PackedBlockAttention2OracleTest \
  -Dsurefire.failIfNoSpecifiedTests=false test
```

Baseline result: 5 tests passed, 0 failures/errors.

The first post-change focused set passed: 6 tests, 0 failures/errors. The added assertions check the `[heads,sequence,headSize]` shape, strides `[headSize,fusedWidth,1]`, aliasing of the fused projection storage, and per-element Q/K/V head selection. Its uncached GQA/causal/sliding-window attention oracle matches for flat and head-major inputs.

An additional cached-prefix comparison was then added. In the most recent run, `PackedBlockAttention2OracleTest` failed: the legacy flat cached path matched the scalar oracle, but the head-major cached path returned `0.1367952526` instead of `0.2502039373` at query row 0, query head 2, component 0. This is a correctness failure in the new cached-layout path and blocks further tuning. The mismatch appears in the cached path with GQA, but its exact source has not been isolated. Do not treat the earlier green uncached test as coverage of cache behavior.

## SparkPromptIT Run

The integration test was run through `verify` in the reactor so its dependency classpath includes the rebuilt tensor module. The run used the bundled AArch64 native SIMD provider (`SIMD=NativeOps`, `PANAMA=PanamaOps`) and passed JUnit with 1 test, 0 failures/errors.

However, the test has no output/token assertion. This run generated token ID `198` (newline) for all 20 requested tokens and returned a blank visible response. That observation is suspicious but cannot be classified as a regression without a pre-change token/trace for the same prompt and provider. It must not be described as output parity.

### One-run profile comparison

The operator supplied this pre-change `SparkPromptIT` profile. One post-change run produced the figures below:

| Profile timer | Supplied baseline | Post-change run | Difference |
| --- | ---: | ---: | ---: |
| `abstractmodel.forward_layers` | 13,207.540 ms | 18,400.365 ms | +39% |
| `generation.prefill` | 7,216.936 ms | 9,101.715 ms | +26% |
| `mlpblock2.forward` | 5,142.832 ms | 5,110.686 ms | -1% |
| `packedblockattention2.score_value` | 2,252.030 ms | 2,525.893 ms | +12% |
| `packedblockattention2.score` | 1,512.546 ms | 1,579.910 ms | +4% |
| `packedblockattention2.value_saxpy` | 1,181.041 ms | 1,288.313 ms | +9% |

This run shows no performance win; the reported attention and prefill times are higher. Treat the comparison as provisional: only one post-change run is available, and the supplied baseline did not include provider/runtime metadata or raw traces to establish a controlled same-machine comparison. Timer totals are nested/inclusive and must not be added together. The source-matched view path is also expected to have different costs between providers; see `Tensor2ViewPerformanceCharacterizationTest` for bounded operation-level measurements.

## Review Gate

Before further production changes, review the cached-prefix mismatch above. The SparkPromptIT run also completed its JUnit test without asserting output, but generated token ID `198` for all 20 positions (blank visible response). The operator's pre-change profile lacks provider/runtime metadata and a token trace, so it cannot establish whether that output is a regression.

After operator review, isolate cached head-major scores versus value accumulation against the flat path, then rerun the synthetic oracle before another SparkPromptIT. For performance, use a same-provider, same-runtime comparison with repeated runs and report the provider selection. Current one-run data shows higher times and provides no measured win.
