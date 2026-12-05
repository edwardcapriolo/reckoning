# Reckoning KV Cache

## What It Is

During transformer inference, every processed token produces key/value (KV) tensors that later attention layers need
to read. Without a KV cache, decoding recomputes the whole prompt and all previous generated tokens for every new
token.

Reckoning stores those tensors so they can be reused:

```text
first request:
  prompt tokens -> prefill -> KV blocks -> generate

next request with the same prefix:
  prompt prefix -> KV cache hit
  prompt suffix -> prefill only for the uncached suffix
  generate from the complete prompt position
```

A prefix-cache hit saves **prefill work**. It does not remove the cost of decoding new tokens, and it does not make a
full-attention layer independent of the growing context.

The cache improves inference by reducing repeated prompt computation and, when shared blocks are enabled, allowing
multiple requests to reuse immutable KV blocks rather than keeping a separate copy for every request.

## Quick Configuration

The settings are supplied when building a model and apply to the model's KV-cache configuration:

```java
KvBufferCacheSettings kv = new KvBufferCacheSettings()
        .withPrefixCacheMode(KvBufferCacheSettings.PrefixCacheMode.SHARED_BLOCKS)
        .withMaxPrefixTokensPerPrompt(8192)
        .withBlockSize(32)
        .withSharedPrefixBlockCacheMaxBytes(512L * 1024 * 1024)
        .withSharedPrefixDiskCacheEnabled(true)
        .withSharedPrefixDiskCachePath(new File("/var/cache/reckoning/kv"));

try (AbstractModel model = AutoModelForCausaLm.newBuilder(fetcher)
        .withKvBufferCacheSettings(kv)
        .buildLocalTransformerModel()) {
    // Generate requests with the model.
}
```

For a simpler in-memory prefix cache:

```java
KvBufferCacheSettings kv = new KvBufferCacheSettings()
        .withPrefixCacheMode(KvBufferCacheSettings.PrefixCacheMode.SNAPSHOT)
        .withMaxPrefixTokensPerPrompt(4096)
        .withMaxEntries(10_000)
        .withBlockSize(32);
```

The cache is block-aligned. With a 32-token block size, a 33-token matching prefix can reuse only the first 32 tokens.

## KV Storage Size

Key and value storage dtypes can be configured independently for dense KV blocks:

```java
KvBufferCacheSettings kv = new KvBufferCacheSettings()
        .withKvKeyDType(DType.BF16)
        .withKvValueDType(DType.BF16);
```

The default dense KV storage is F32 for both keys and values. Lower-precision storage reduces memory and disk traffic,
but can introduce numerical drift. Key precision affects attention scores; value precision affects the attention output.

Current constraints:

- Dense blocks support independent key/value dtypes.
- `MSE_TURBOQUANT` committed blocks currently require F32 key/value settings.
- Mutable active blocks remain writable dense storage.
- Cache lookup requires an exact compatible dtype/layout configuration; it does not silently convert blocks.

## Disk Persistence And Savings

Shared KV blocks can be written to a configured disk cache:

```java
KvBufferCacheSettings kv = new KvBufferCacheSettings()
        .withPrefixCacheMode(KvBufferCacheSettings.PrefixCacheMode.SHARED_BLOCKS)
        .withSharedPrefixDiskCacheEnabled(true)
        .withSharedPrefixDiskCachePath(new File("/var/cache/reckoning/kv"))
        .withSharedPrefixDiskCacheMaxBytes(2L * 1024 * 1024 * 1024)
        .withSharedPrefixDiskCacheAdmitMinTokens(256);
```

The disk cache stores immutable committed KV blocks keyed by model/runtime/tokenizer/prefix identity. A later process
can reload a compatible block and attach it to a new session. It is not a raw dump of an active request and it is not
safe to reuse across incompatible model files, tokenizers, dtypes, layouts, or tensor-parallel assignments.

MSE TurboQuant compresses committed KV rows before storage. In a representative Qwen3-4B-JQ4 prefix-cache measurement:

```text
raw prefix KV:       ~90 MB
TurboQuant storage:  ~10-12 MB
memory reduction:    ~87%
```

Those are representative measurements, not a universal ratio. TurboQuant adds encode/decode work and can cause output
drift because restored KV values are approximate. It is most useful when prefix-cache capacity or disk footprint is more
important than exact KV reconstruction.

## Scope

Reckoning's current generation cache is KVCache2:

```text
KVCache2
  request-local KvCacheSession
  mutable active blocks
  immutable committed KvBlocks
  optional shared block manager and disk-backed shared blocks
```

`LocalGenerationBackend` requires `usesKvCache2Generation()` and opens a `KvCacheSession` through `KvCacheManager`.
Spark uses this path.

## KVCache2 Architecture

### Active Request Path

```text
model.generate()
      |
      v
LocalGenerationBackend
      |
      +-- open KvCacheSession -----------------------------+
      |                                                    |
      v                                                    v
KvCacheManager                                      KvCacheSession
      |                                             length = N
      |                                             mutable tail
      |                                             committed blocks
      |                                             shared leases
      |                                                    |
      |                                                    v
      |                                             KvReadView
      |                                                    |
      |                                                    v
      |                                             attention kernel
      |
      +-- optional lookup/admission --> KvBlockManager
                                             |
                                             +-- memory blocks
                                             +-- optional disk blocks
```

```text
KvCacheManager
  opens request-local sessions
  owns group policies and layer routing

KvCacheSession
  tracks logical sequence length
  owns mutable tail blocks
  attaches immutable block leases
  exposes KvReadView

MutableKvBlock
  writable active KV rows
  commits to immutable storage when full

KvBlock
  immutable block metadata and storage

KvBlockStorage
  DENSE
  MSE_TURBOQUANT

KvBlockManager
  concurrent shared immutable block ownership
  leases, reference counts, eviction, optional disk store
```

Every request gets a distinct `KvCacheSession`. A session may write its mutable tail and may retain immutable blocks
from the shared manager. Shared blocks are never mutated by an active request.

### Block lifecycle

1. Attention writes key/value rows through a `KvWriteCursor`.
2. Rows are stored in a mutable block.
3. A full block is committed into the configured `KvBlockStorage` layout.
4. A committed block may be admitted to `KvBlockManager` under a complete `KvBlockKey`.
5. A later request retains the block through a `KvBlockLease`.
6. Session close or crop releases leases.
7. The manager evicts unreferenced blocks by its resident-byte budget and closes them after the final lease releases.

Only immutable committed blocks are shareable. Mutable or partial tail blocks remain request-local.

## Cache Modes

### Prefix Lookup Modes

```text
prompt token blocks
        |
        v
   block hash chain
        |
        +-----------------------------+
        |                             |
        v                             v
 SNAPSHOT mode                 SHARED_BLOCKS mode
        |                             |
 copy snapshot rows           retain KvBlockLease
 into new session              on immutable KvBlock
        |                             |
        +-------------+---------------+
                      v
              prefill uncached suffix
              at original positions
```

`KvBufferCacheSettings.PrefixCacheMode` selects the prefix-cache mechanism:

```java
KvBufferCacheSettings.PrefixCacheMode.SNAPSHOT
KvBufferCacheSettings.PrefixCacheMode.SHARED_BLOCKS
```

### SNAPSHOT

The snapshot mode stores block-aligned prefix snapshots. A hit restores/copies stored rows into a new `KvCacheSession`. Snapshot
compression may be `NONE`, `LZ4`, or `MSE_TURBOQUANT`.

Snapshot mode is mechanically defined by these invariants:

- Lookup is block-aligned.
- The uncached prompt suffix keeps its original absolute positions.
- Decode starts after the complete prompt, not after the cached prefix length.
- Copied KV rows round-trip their values.

Exact generated-token equality between a cold prefill and a cache-hit prefill is not currently guaranteed for every
model/provider configuration. Split-prefill numerical equivalence must be proven before claiming transparent output
preservation.

### SHARED_BLOCKS

The shared mode uses `KvBlockManager`. Prefix lookup retains immutable committed `KvBlock` instances and attaches
leases to the new `KvCacheSession`.

Shared blocks are keyed by model/runtime/tokenizer identity, token-block hash chain, position, block size, KV dtypes,
storage layout, RoPE/attention configuration, and tensor-parallel ownership. Exact key matches are required; the cache
does not silently convert dtypes or storage layouts.

### Block Lifecycle

```text
                 write token rows
                       |
                       v
              +-------------------+
              | MutableKvBlock    |
              | request-local     |
              +-------------------+
                       |
             block becomes complete
                       |
                       v
              +-------------------+
              | KvBlock           |
              | immutable storage |
              +-------------------+
                       |
                 admit + retain
                       |
                       v
              +-------------------+
              | KvBlockManager    |
              | refcount + budget |
              +-------------------+
                 |              |
          memory hit       disk-backed hit
                 |              |
                 +------v-------+
                        |
                 KvBlockLease
                        |
                 session close/crop
                        |
                 release lease
```

## Disk Storage

`KvBlockManager` can use `KvBlockDiskStore` for shared immutable blocks. Cold shared blocks may be serialized to disk and
loaded again by an exact `KvBlockKey` match. The disk key includes model, tokenizer, runtime layout, dtype, storage
format, and tensor-parallel ownership metadata.

Disk-backed shared blocks are still immutable blocks with leases. Disk I/O is observable and must not be treated as free
attention-path work.

## TurboQuant

`MSE_TURBOQUANT` is an immutable KV storage layout, not a model-specific attention implementation. It stores encoded
KV rows using normalized coordinates, deterministic rotation, a scalar codebook, packed codes, and per-row norms.

Current tradeoffs:

- It reduces committed KV storage size.
- It adds encode cost on commit and decode cost on read.
- Reconstruction is approximate.
- It can change model output unless drift is measured for the model/provider configuration.
- It is not automatically a faster attention kernel.

The storage policy applies to committed KVCache2 blocks. Mutable active blocks remain dense.

## FULL And SLIDING Groups

KVCache2 supports independent physical cache groups through `KvCacheGroupPolicy`:

```java
KvCacheGroupPolicy.full("full")
KvCacheGroupPolicy.sliding("sliding", window)
```

`FULL` retains the complete visible history. `SLIDING` retains only the configured persistent window and evicts old
complete blocks when the logical length advances.

```text
FULL group, length = 12

  [0][1][2][3][4][5][6][7][8][9][10][11]
   <----------- all rows visible ------------>

SLIDING group, window = 4, length = 12

  [0][1][2][3][4][5][6][7][8][9][10][11]
                             <--- visible --->
                               [8][9][10][11]
```

The public session/read-view boundary is shared, but the group policy controls:

- Layer-to-group routing.
- Persistent row start.
- Page selection.
- Read/write validation.
- Block eviction.
- Prefix-cache key identity.

### Spark X2.6

Spark X2.6-1.7B has 28 layers:

- 21 `sliding_attention` layers with a 512-token window.
- 7 `full_attention` layers at zero-based indexes `3, 7, 11, 15, 19, 23, 27`.

Its full and sliding layers also use different RoPE configurations. KVCache2 must preserve those layer policies and must
not treat the entire model as one uniform sliding cache.

```text
Spark X2.6 layer routing (28 layers)

layer:   00 01 02 03 04 05 06 07 08 09 10 11 12 13 ... 27
policy:   S  S  S  F  S  S  S  F  S  S  S  F  S  S ...  F
window:  512 512 512 all 512 512 512 all 512 512 ... all

S = SLIDING group
F = FULL group
```

The model has a 1,048,576-token configured context window. That does not make every request cheap: full-attention
layers still scan their complete visible history, while sliding layers are bounded by the window.

## Attention Read Contract

Attention reads KV through `KvReadView`, row views/copies, or page views. The cache implementation owns storage and
retention; model attention should not reach into mutable block maps.

For a normal full-cache read:

```text
visible prefix rows + current rows
  -> score computation
  -> softmax/masking
  -> value accumulation
```

For a sliding group, the read view exposes only the policy's retained range. Absolute token positions remain stable even
when the physical cache has evicted older blocks.

## Configuration And Defaults

Important settings include:

- `blockSize`: token rows per cache block; default `32`.
- `maxPrefixTokensPerPrompt`: prefix-cache lookup/admission limit.
- `prefixCacheMode`: `SNAPSHOT` or `SHARED_BLOCKS`.
- `prefixCompression`: compression for snapshot prefix entries.
- `kvBlockStoragePolicy`: committed KV2 layout, currently `DENSE` or `MSE_TURBOQUANT`.
- `kvKeyDType` and `kvValueDType`: dense active KV dtypes.
- `sharedPrefixBlockCacheMaxBytes`: resident shared-block byte budget.
- shared disk-cache path, byte budget, admission token threshold, and writer queue size.
- active disk-page working directory, retention, and sweeper settings.

The default KVCache2 committed layout is dense. Compression and disk persistence are opt-in behaviors.

## Testing Invariants

Tests should be organized around these contracts:

### Mechanical cache tests

- Block-aligned lookup.
- Absolute suffix positions.
- Decode-start position and token budget.
- KV row copy/view round trips.
- Mutable-tail and committed-block lifecycle.
- Lease retain/release and eviction behavior.

### Group-policy tests

- FULL retains all visible rows.
- SLIDING retains the policy window.
- Layer routing maps global layer indexes to local group indexes.
- Page indexes and row positions remain absolute.
- Spark's 21 sliding and 7 full layers use their configured policies.

### Storage tests

- Dense committed blocks.
- MSE TurboQuant encode/decode and drift measurements.
- Shared block admission, lookup, leases, and byte-budget eviction.
- Disk load/store key validation and cleanup.

### Output tests

Compare cold and cached generated output only after split-prefill equivalence is established for the specific model,
provider, dtype, and attention configuration. A text mismatch alone does not prove a cache defect.

## Current Limitations

- Snapshot and shared-block prefix caches are separate modes.
- Active disk pages are not durable prefix entries.
- Approximate TurboQuant storage can change outputs.
- Exact cold/cache output equivalence is not a universal guarantee.
- Full-attention layers remain context-length dependent even when sliding groups are configured elsewhere in the model.
- The cache does not perform implicit dtype or storage-layout conversion on lookup.
