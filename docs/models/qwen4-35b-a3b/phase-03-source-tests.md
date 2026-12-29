# Phase 3: Source And Characterization Test Plan

## Status

Complete for operator review. No Qwen4 production implementation or characterization test has been
added yet.

## Source Authority

The behavioral authority is the Hugging Face Transformers Qwen4 implementation, not the community
checkpoint conversion:

- `qwen4_exp` modular source, which contains the shared Qwen4 text implementation.
- Generated Qwen4 modeling source used by `Qwen4MoeForCausalLM` and
  `Qwen4MoeForConditionalGeneration`.
- The pinned checkpoint config and tensor index for `Profundal/Qwen4-7B-Dense`.
- The checkpoint's `chat_template.jinja` and `tokenizer_config.json` for text prompt behavior.

The community checkpoint is the first real-weight integration fixture. It is not an output oracle
for official Qwen4-35B-A3B because it retains only 32 experts per layer, routes all 32 experts, uses
a reduced n-gram vocabulary, and omits MTP and vision.

## Characterization Principles

- Use tiny synthetic tensors with the real checkpoint tensor names and scaled shapes.
- Keep the reference implementation independent of the production tensor operation where practical.
- Test both full-sequence prefill and one-token decode.
- Assert shapes, dtype boundaries, finite values, cache ownership, and operation ordering before
  comparing end-to-end logits.
- Use deterministic values that make routing, masking, recurrence, and stream mixing observable.
- Do not use generated text as the first correctness oracle.
- Exercise Panama first and add native/SIMD comparisons where the operation has a production native
  path.

## Source-To-Test Matrix

| Source behavior | Required invariant | Planned target test | Status |
|---|---|---|---|
| `Qwen4MoeTextGatedDeltaNet` projection, convolution, gated delta rule, and output gate | QKV/Z/A/B projections, causal depthwise convolution, beta sigmoid, negative decay, recurrent update, gated RMSNorm, and output projection occur in source order | `Qwen4GatedDeltaNetCharacterizationTest` | required |
| Qwen4 full-attention QSA/indexer path | Indexer scores compressed keys, selects bounded top-k token positions, gathers the corresponding KV rows, applies partial RoPE to ordinary Q/K, and preserves causal visibility | `Qwen4SparseAttentionIndexerCharacterizationTest` | required |
| `Qwen4MoeTextSparseMoeBlock` and packed experts | Router softmax and top-k selection are deterministic; packed gate/up weights split correctly; expert outputs are accumulated by source token; shared expert is sigmoid-gated and added | `Qwen4PackedMoeCharacterizationTest` | required |
| Qwen4 hyper-connection stream mixers | Stream count, learned input mixing, branch injection, normalization, and residual stream ownership match source order | `Qwen4HyperConnectionCharacterizationTest` | required |
| `Qwen4MoeTextNGramEmbedding` and `Qwen4MoeTextPLELayer` | Hash multipliers, prime-sized head vocabularies, offsets, EOS segment reset, PLE key/value projections, gated value, and dilated convolution match source | `Qwen4PleNGramHashingCharacterizationTest` | required |
| Transformers `Cache` state for linear attention, convolution, n-gram history, PLE convolution, and full attention | Prefill followed by decode equals a single continuous sequence; state is request-local; cache updates do not mutate another request | `Qwen4RecurrentCacheCharacterizationTest` | blocking |

## 1. Gated DeltaNet Linear Attention

### Source behavior

The source path projects each hidden row into Q/K/V, Z, beta, and decay-control values. Q/K are
reshaped into 16 key heads, V into 32 value heads, and K/Q are repeated to match value heads. A
depthwise causal convolution runs before splitting Q/K/V. Beta is sigmoid-activated. The decay is:

```text
g = -exp(A_log) * softplus(a + dt_bias)
```

The source uses Q/K L2 normalization and a `1 / sqrt(key_head_dim)` query scale inside the gated
delta rule. Prefill uses chunked computation with an optional sequential tail; decode uses the
recurrent one-token rule. The recurrent state has shape:

```text
[batch, value_heads, key_head_dim, value_head_dim]
```

The output is gated RMSNorm using `z`, then projected back to hidden size.

### Synthetic fixture

- Batch sizes `1` and `2`.
- Prefill lengths `1`, `3`, `5`, `64`, and `65` to cover chunk boundaries.
- `key_heads=2`, `value_heads=4`, `key_head_dim=4`, `value_head_dim=4` for the smallest oracle.
- Production-shaped case using `key_heads=16`, `value_heads=32`, and head dimensions `128`.
- Nonzero convolution weights, `A_log`, `dt_bias`, beta projection, and Z projection.
- Deliberately distinct Q/K/V rows so recurrence and head repetition are observable.

### Assertions

- Chunked prefill equals the independent sequential reference within dtype tolerance.
- Decode from the final prefill recurrent state equals continuous sequential execution.
- Convolution state contains only the configured causal history.
- `A_log` and `dt_bias` are not stored in shared model state after a request begins.
- Output dtype returns to the input hidden-state dtype.
- No NaN or infinity appears for finite BF16 inputs.

## 2. Qwen Sparse Attention Indexer

### Source behavior

Full-attention layers do not attend over all cached positions unconditionally. The QSA indexer
projects query/key index vectors, normalizes them, compresses key history by the configured ratio,
computes index scores, selects a bounded budget of complete blocks, and builds the attention mask from
the selected positions. Ordinary Q/K use separate Q/K normalization and partial RoPE. The selected
KV rows then enter grouped full attention with two KV heads and sixteen query heads.

### Synthetic fixture

- Sequence length `9`, compression ratio `2`, budget `4`, and one query row.
- Distinct compressed key blocks whose expected scores have an unambiguous ordering.
- A causal boundary where a future block has a higher score but must not be selected.
- Separate tests for budget smaller than available blocks, budget equal to available blocks, and a
  one-token decode against a populated cache.

### Assertions

- Selected block and token indices match an independent top-k reference.
- Future positions are never visible.
- Ties resolve deterministically according to the source top-k behavior.
- The selected KV gather preserves original position order required by attention.
- Query/key partial rotary leaves the non-rotary suffix unchanged.
- Decode selection includes the new token and retains valid prior selected history.

## 3. Packed MoE Experts

### Source behavior

The source stores expert gate/up projections in one packed tensor and down projections in another.
The router computes FP32 softmax probabilities, selects top-k experts, and optionally normalizes the
selected weights. Each expert processes only its assigned token rows. Results are weighted and
index-added to the original token rows. The shared expert runs for every token and is multiplied by a
scalar sigmoid gate before being added to routed expert output.

### Synthetic fixture

- Two tokens, four experts, and two experts per token for the minimal routing oracle.
- One token routed to one expert and one token routed to two experts.
- Gate/up packed rows with different constants so split order is visible.
- Shared expert gate values chosen to produce approximately `0`, `0.5`, and `1` sigmoid outputs.
- A production-shaped metadata case with `32` experts and `topk=32` from the selected checkpoint.

### Assertions

- Packed `gate_up_proj` splits into gate then up in source order.
- Expert outputs are accumulated to the correct original token rows.
- Routing weights are applied after down projection, not before activation.
- Shared expert output is added after routed expert accumulation.
- No expert weight is loaded using the original 256-expert ID without applying the retained-expert
  metadata.
- Empty expert assignments do not allocate or execute an expert projection.
- Router behavior is stable for equal scores and does not produce non-finite probabilities.

## 4. Hyper-Connections

### Source behavior

Qwen4 maintains multiple residual streams and uses learned low-rank input mixers, normalization, and
branch injection around attention and MLP sublayers. The exact operation order must be copied from
the Transformers hyper-connection implementation rather than inferred from ordinary residual
addition. Attention and MLP hyper-connections have separate parameter sets.

### Synthetic fixture

- Hidden size `4`, stream count `2` and then `4`, low rank `2`.
- Identity-like mixer weights for a transparent baseline.
- Non-symmetric mixer and injection weights to expose transpose/order errors.
- Separate attention branch and MLP branch values.
- A zero branch and a nonzero branch to verify injection and stream preservation.

### Assertions

- Stream dimension is preserved at every block boundary.
- Input mixing occurs on the source side of the branch, not after branch output projection.
- Normalization is applied to the same stream grouping and dtype as the source.
- Attention and MLP parameter namespaces cannot be accidentally shared.
- A zero injected branch leaves the expected residual stream unchanged.
- Interleaved requests cannot observe another request's mutable stream buffer.

## 5. PLE N-Gram Hashing

### Source behavior

The PLE path builds hashed bigram and trigram IDs using deterministic per-layer multipliers, prime
vocabulary sizes, and per-head offsets. EOS starts a new segment and must not be crossed by shifted
n-grams. The resulting embeddings are projected into PLE keys and values. Query/key normalization
produces a signed square-root gate; the gated value is normalized and passed through a dilated
depthwise convolution before being added to the PLE output.

### Synthetic fixture

- Vocabulary size `32`, n-gram size `3`, heads per n-gram `2`, and base hash vocabulary `101`.
- One token sequence without EOS, one with EOS in the middle, and one with two EOS boundaries.
- Explicit expected prime sizes, offsets, multipliers, and hashed IDs generated independently.
- PLE embedding width `8`, hidden size `4`, stream count `2`, convolution kernel `3`, dilation `3`.
- Separate prefill and decode calls with cached two-token context.

### Assertions

- Prime search and offset accumulation match the source exactly.
- Hash arithmetic uses the source 64-bit masking and SplitMix constants.
- EOS prevents cross-segment n-grams and is used for initial context padding.
- Cached context is copied before update and contains only the configured history.
- PLE gate uses signed square-root magnitude and sigmoid in the source order.
- Dilated convolution output drops prepended cache rows and returns only current rows.
- PLE output returns to the hidden-state dtype.

## 6. Recurrent And Cache State Behavior

### Source state categories

The Qwen4 cache must distinguish at least these request-local states:

- Linear-attention recurrent matrix per layer.
- Linear-attention causal convolution state per layer.
- PLE convolution state per PLE layer.
- PLE token-history context for n-gram construction.
- Full-attention key/value cache for QSA layers.
- Optional intermediate recurrent states needed when a prefill ends with cached decode rows.

### Test scenarios

1. Run a five-token prefill, then decode one token; compare against a six-token continuous reference.
2. Split a prefill at every position from `1` through `N-1`; all splits must match continuous output.
3. Interleave two requests with different token histories; neither may change the other's state.
4. Close one request and verify its recurrent, convolution, PLE, and KV buffers are released.
5. Reuse a cache object after reset and verify no old token history or recurrent matrix remains.
6. Exercise a prefill ending in a partial DeltaNet chunk and a one-token decode.
7. Exercise QSA cache selection after multiple decode steps and verify causal positions.

### Assertions

- Cold continuous and split prefill/decode outputs match at named checkpoints.
- Cache position accounting is independent for linear and full-attention layers.
- Recurrent state belongs to the request/session, never the model singleton.
- Cache state shapes remain stable across prefill and decode transitions.
- All state tensors preserve their required source dtype or explicitly documented accumulation dtype.
- Cache misses initialize zero recurrent state and EOS-filled PLE history where the source requires it.

## Test Ordering

Implement and land the tests in this order:

1. PLE hashing and n-gram ID reference, because it is deterministic and independent of tensor math.
2. Packed MoE expert routing, because it establishes the reduced-checkpoint weight layout.
3. Hyper-connections, because they define the block stream contract.
4. Gated DeltaNet recurrence and convolution state.
5. QSA indexer and sparse attention gather.
6. Combined recurrent/cache behavior across all state categories.

The first five tests may use synthetic tensors only. The cache test should additionally load the
smallest available real checkpoint tensors after the config and weight-loader slices exist.

## Phase 3 Gate

Phase 3 is complete when this matrix is accepted as the source-to-test contract. Phase 4 may then
create deterministic source reference traces and synthetic fixtures. No Qwen4 model implementation
should be presented as structurally verified until these tests have red assertions, production
implementations, and green results.

## References

- Qwen4 checkpoint: `Profundal/Qwen4-7B-Dense@90aa749001d73918cfc10ee185d291a4daa1d029`
- Official Qwen4 model card: `https://huggingface.co/Qwen/Qwen4-35B-A3B`
- Transformers modular source: `https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen4_moe/modular_qwen4_moe.py`
- Transformers generated source: `https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`
- Existing Qwen4 tensor inventory: `docs/models/qwen4-35b-a3b/phase-02-inventory.md`
