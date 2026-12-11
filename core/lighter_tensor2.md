# Lighter: Reckoning's Java Tensor Library

Lighter is a stand-alone Java tensor library, published as the `io.teknek.reckoning:tensor` Maven artifact and used inside Reckoning. It is built for the tensor operations that dominate model inference, with an API that can run through four provider implementations:

- **Panama**: Java Vector API kernels; the default provider when constructing `new Lighter()`.
- **Native SIMD**: optional native C kernels, reached through generated Java FFM bindings.
- **GPU**: targeted WebGPU/Dawn kernels for supported device-resident operations.
- **Naive**: straightforward Java reference operations, primarily useful as a correctness oracle.

The side-by-side Panama and native SIMD implementations are a distinctive part of Lighter: Java applications can use an in-JVM vector path and an architecture-specific native path through the same operation API. The name is a small wordplay on PyTorch; in British English a torch is a flashlight, too.

This page describes the current `tensor2` path. Older tensor/provider paths remain in the repository for compatibility, but new tensor work should follow the `tensor2` boundaries unless a legacy caller requires otherwise.

## Why Lighter has a provider boundary

Earlier tensor providers could call one another when they did not support a requested shape. That made bring-up convenient, but it was difficult to tell whether the selected implementation had really handled the operation. A passing test could be rescued by a slower delegate, obscuring both missing capability and performance regressions.

Lighter centralizes provider selection. A `TensorOps` method returns either success or `OpSupport.Unsupported`:

```java
Either<OpSupport, Void>
```

- A provider returns `Right(null)` only after it performed the operation.
- A provider returns `Left(OpSupport.Unsupported)` if it cannot perform the request correctly.
- Lighter tries configured providers and records success, rejection, elapsed time, and optional provider-observer events.

The distinction is important: providers do not silently delegate to one another. Provider ordering and any higher-level rewrite/dispatch logic belong to Lighter and its caller. Successful output alone does not prove which provider ran; use metrics, a provider observer, or a direct provider test when that matters.

The API uses builder-shaped operation objects such as `BatchDotProduct`, `Accumulate`, `ArgMax`, and `Neg`. They make operands, ranges, and output ownership visible at the call site. This is the DSL-shaped part of Lighter: the operation is described as data and dispatched to a provider, rather than encoded only as a long positional call.

## Modules and integration boundary

The relevant module split is:

| Module | Responsibility |
| --- | --- |
| `tensor` | `TensorRef`, operations/builders, allocator, Panama provider, and Naive provider. |
| `native` | Native SIMD/GPU providers, C kernels, and generated bindings. |
| `safetensors` | Safetensors metadata and mapped model-weight loading into `TensorRef`. |
| `core` | Model/runtime construction and provider wiring. |

The tensor module does not depend on native C. Runtime construction can discover native support and inject it when available. Applications can also construct a `Lighter` with an explicit provider map. `new Lighter()` uses Panama by default.

The artifact is published to Maven Central as `io.teknek.reckoning:tensor`. The module currently targets JDK 25 and compiles with `jdk.incubator.vector` enabled for the Panama implementation. Check Maven Central for the released version rather than copying the repository's development snapshot version.

## Tensor references, storage, and ownership

`TensorRef` is the Tensor2 handle for a logical tensor. It carries:

- shape and dtype;
- backing storage and device identity;
- row stride and per-dimension strides for views;
- parent lifetime for borrowed views;
- quantization sidecars where applicable.

Allocated tensors are owned and should be closed. Borrowed/mapped tensors have different ownership rules; a view retains its parent and becomes unusable when the parent closes. Check the specific constructor and lifecycle before closing wrappers or exposing storage to another layer.

Safetensors weights can be exposed as read-only mapped `TensorRef` instances, avoiding an eager copy of the dense payload. The `TensorRef` abstraction separates logical shape/indexing from raw storage access, while provider capability checks protect kernels that require a particular layout.

## Dtypes and model weights

The current Tensor2 allocator supports:

- dense floating-point tensors: `F32`, `F16`, `BF16`;
- block-scaled quantized tensors: `I8`, `Q4`.

Other values present in the shared `DType` enum (for example boolean and integer dtypes) do not currently have Tensor2 allocator/storage support. Storage availability does not imply that every operation or provider supports every dtype combination: check the operation implementation and provider tests.

### Q4 and I8 storage

Q4 values are packed at four bits per value and are accompanied by F32 scale sidecars. The scale layout is block-based: a scale describes a block of 32 values. I8 tensors also use block scales. Operations that consume quantized data must keep payload and scale offsets aligned and consistent.

Providers explicitly reject unsupported quantized ranges/layouts instead of pretending that packed payload bytes are ordinary dense floats. Views may preserve the quantization axis and sidecar mapping, but a transpose that moves that axis can make the quantized layout noncanonical; such a view can remain readable but raw quantized kernels must reject it unless they explicitly support that mapping.

For the JQ4 model-file convention, conversion policy, and scale sidecar naming, see [JQ4 tensor format](jq4_tensor_format.md).

## The four providers

### Panama: Java Vector API

Panama is Lighter's default Java provider and its production Java baseline. It uses the Java Vector API for vectorized operations, with scalar cleanup where needed for tails. The supported vector species and dtype/kernel combinations are operation-specific. Treat Panama as a real production path: prove its correctness first, then compare other providers against it on realistic shapes.

### Native SIMD

The optional native provider is implemented in `native/src/main/java/io/teknek/reckoning/tensor2/NativeOps.java` and `native/src/main/c/tensor2/`. The native tensor2 path includes AArch64 NEON and x86 AVX-family code paths. It uses FFM bindings to reach C, and can reject unsupported shapes so Lighter can try another configured provider.

Native SIMD is not a complete replacement for Panama. Coverage differs by operation and dtype, and some paths remain Java-side. A startup provider label does not prove every operation ran natively; inspect operation-level provider metrics or run direct-provider tests.

### GPU

The GPU provider uses WebGPU/Dawn and requires GPU-resident tensors for operations it supports. Its tensor2 support is targeted rather than general; the current batch-dot GPU path is focused on F32/I8 inputs with Q4 weights and compatible block-aligned layouts. Unsupported operations should be rejected and handled by an available provider at the Lighter boundary.

See [GPU output projection](gpu_output_projection.md) for a model-level example of targeted CPU/GPU execution. Do not describe this as a full GPU model backend.

### Naive

Naive implements simple reference behavior in Java. It is useful for tests and small correctness oracles, but it is not suitable as a hidden inference fallback. Provider tests should compare Panama, native SIMD, and GPU implementations directly against an oracle where practical, and should assert that the intended provider actually accepted the request.

## Operations and views

Lighter offers builder-based tensor operations for common inference work: batch dot products, row projections, accumulation, scaling, reshape/conversion, quantization, and composite operations. The set of operations is intentionally inference-focused rather than a general-purpose replacement for NumPy or a full tensor compiler.

`BatchDotProduct` computes dot products between rows of A and rows of B. If A has shape `[M, K]` and B has shape `[N, K]`, the result is `[M, N]`; each B row contributes a result column. The operation object carries row/column offsets and range lengths explicitly. In attention, this allows a query-row window to be read without first copying it into a temporary tensor.

### Spark max reduction

`Lighter.max(new MaxReduction(input).dim(-1).keepDim(true))` implements Spark's
`input.max(dim=-1, keepdim=True)` call and returns a `MaxReductionResult` pair:

- `values`: maximum values with the last dimension retained at size one and the input dtype preserved;
- `indices`: zero-based first-maximum positions with the same retained-dimension shape.

The current provider kernels accept `dim=-1`. `keepDim=false` is supported when the squeezed output remains rank two or greater; Tensor2 currently cannot represent rank-one outputs. The all-dimensions and elementwise `torch.max` overloads are separate operations and are not needed by this Spark call.

PyTorch returns max indices as `int64`. Tensor2 does not yet support I64 tensor storage/access, so the current indices tensor uses F32. This is an explicit temporary dtype deviation, not PyTorch dtype parity. F32 represents every integer exactly only through `2^24`; Spark's configured context bound is below that, but general I64 index support is still required for a faithful tensor dtype contract. Add Tensor2 I64 support and change this output to I64 before treating the operation as fully dtype-faithful.

The current reduction kernels support the last dimension of dense, contiguous CPU tensors. Panama handles F32, BF16, and F16 with Java vectors and provider-pool row scheduling. Native SIMD handles F32; unsupported Native dtypes fall through to another configured provider. Naive is the correctness reference. Spark's `eager_attention_forward` consumes `.values`; Lighter retains both tuple outputs.

### Spark attention softmax operation order

The source sequence is kept as separate Lighter calls:

```java
try (MaxReductionResult max = lighter.max(new MaxReduction(attnWeights).dim(-1).keepDim(true));
     TensorRef shifted = lighter.subtract(attnWeights, max.values());
     TensorRef probabilitiesF32 = lighter.softmax(new Softmax(shifted).dim(-1).dtype(DType.F32));
     TensorRef probabilities = lighter.reshape(probabilitiesF32, query.dType())) {
    // probabilities is the result of query-dtype cast, corresponding to .to(query.dtype)
}
```

`subtract` is out-of-place, like PyTorch tensor subtraction. `softmax` computes and returns F32 probabilities; the dtype conversion is a separate `reshape` call, matching the source's `.to(query.dtype)`. The existing `CompositeOps.scaledSoftMax` combines stabilization, exponentiation, and normalization and is retained as the performance/correctness comparison baseline. It is a composite Java implementation, not a native fused softmax kernel. Panama supports the separate operations for F32/BF16/F16; Native SIMD currently supports F32.

`TorchAttentionSoftmaxTest` checks the separate sequence against a scalar F32 softmax reference and compares it with `scaledSoftMax`. `TorchAttentionSoftmaxNativeTest` checks the Native F32 path. `TorchSoftmaxPerformanceCharacterizationTest` reports two warmups and five-sample medians for fused and separate paths. One run on Alpine Linux AArch64/QEMU produced:

| Provider | Dtype | Shape `[rows, columns]` | Fused (µs) | Separate (µs) | Separate / fused |
| --- | --- | ---: | ---: | ---: | ---: |
| Panama | F32 | `[1, 512]` | 379.38 | 2,297.71 | 6.06× |
| Panama | F32 | `[1, 4096]` | 1,382.43 | 2,511.37 | 1.82× |
| Panama | F32 | `[32, 2048]` | 10,359.57 | 20,199.78 | 1.95× |
| Panama | BF16 | `[1, 512]` | 922.85 | 3,257.97 | 3.53× |
| Panama | BF16 | `[1, 4096]` | 1,483.63 | 4,095.10 | 2.76× |
| Panama | BF16 | `[32, 2048]` | 12,805.93 | 16,225.55 | 1.27× |
| Native SIMD | F32 | `[1, 512]` | 58.06 | 22.95 | 0.40× |
| Native SIMD | F32 | `[1, 4096]` | 370.56 | 35.40 | 0.10× |
| Native SIMD | F32 | `[32, 2048]` | 5,727.42 | 271.94 | 0.05× |

In this run, Panama's fused path was faster for all measured shapes; Native F32's separate path was faster. These are one-run characterization results, not a stable performance claim. Native SIMD currently supports only F32 for the separate operations; BF16/F16 requests fall through to Panama. Its Linux softmax uses SIMD for max/subtract/sum/scale, with scalar `expf` in the existing native exponential helper.

A subsequent user-run on macOS ARM64 with the native library showed a materially different Native result; macOS uses Accelerate `vvexpf` in `exp_f32`, unlike the scalar Linux `expf` path above:

| Provider | Dtype | Shape `[rows, columns]` | Fused (µs) | Separate (µs) | Separate / fused |
| --- | --- | ---: | ---: | ---: | ---: |
| Panama | F32 | `[1, 512]` | 553.17 | 3,086.08 | 5.58× |
| Panama | F32 | `[1, 4096]` | 1,407.83 | 2,760.54 | 1.96× |
| Panama | F32 | `[32, 2048]` | 9,195.00 | 12,874.04 | 1.40× |
| Panama | BF16 | `[1, 512]` | 933.38 | 3,667.13 | 3.93× |
| Panama | BF16 | `[1, 4096]` | 1,424.33 | 3,521.83 | 2.47× |
| Panama | BF16 | `[32, 2048]` | 13,513.17 | 16,654.79 | 1.23× |
| Native SIMD | F32 | `[1, 512]` | 61.25 | 40.96 | 0.67× |
| Native SIMD | F32 | `[1, 4096]` | 353.54 | 47.83 | 0.14× |
| Native SIMD | F32 | `[32, 2048]` | 5,460.21 | 152.38 | 0.03× |

This confirms the provider/runtime difference materially changes the comparison: the separate Native path is faster on the supplied macOS ARM64 run, while Panama's fused path remains faster in these measurements. This is also one characterization run, so treat the numbers as host-specific.

The `tensor2` view APIs include:

- `RowView` for a rank-2 column window;
- `ReshapeView` for a zero-copy reshape when source strides admit it;
- `TransposeView` for a zero-copy axis swap.

Views alias their parent storage and carry logical strides. A Spark-shaped fused Q/K/V projection can be windowed, reshaped into batch/sequence/head dimensions, then transposed so each selected head is a row-strided view into the fused projection. The head-dimension values remain adjacent; sequence rows are separated by the original fused-row stride.

Correctness and fast-path support are separate questions. Tests establish view indexing and aliasing, while provider tests establish whether a specific kernel consumes or rejects that stride pattern. Do not assume that because `TensorRef.get(...)` can read a view, every vector/native/GPU operation can use it directly.

## `BatchDotProduct` kernel terminology

The `GemmKernel` enum describes provider/dispatch strategy; the names do not all denote different tiled matrix-multiply algorithms:

| Name | Meaning in Tensor2 |
| --- | --- |
| `BATCH` | Ask the provider to run its batch-dot path. |
| `ROW` | Compute output dot products along K. Panama's `RowDotProductGemmer` vectorizes along K; the native BF16 path uses a C row-dot implementation. It is not a cache-blocked matrix kernel. |
| `CHUNK` | Partition selected B rows/output columns into chunks (currently 64 rows in Panama and native paths), then run the batch kernel for each chunk. `Threading.PROVIDER` can run multiple chunks concurrently. A single chunk adds no parallelism at this layer. |
| `TILED` | Lighter-level scheduling over selected B rows/output columns using `tileSize` (default 256). For BF16×BF16 it delegates each tile to `ROW`; other supported cases delegate to `BATCH`. This is not currently a cache-tiled GEMM microkernel. |

`Threading.NONE` and `Threading.PROVIDER` are independent from the kernel enum. Always report both the requested strategy and actual dispatched path. For example, `Lighter.batchDotProduct` rewrites a default BATCH request with BF16 weights and F32 output to CHUNK + PROVIDER. At 64 or fewer selected B rows, the Panama implementation has only one 64-row chunk, so that rewrite does not parallelize the range.

Do not confuse this with `TensorPlan` chunking. `TensorPlan.chunked(operation, offset, length)` divides a general linear range among callback tasks. TensorPlan fused maps can execute several operations chunk-locally, for example activation then multiply, rather than making separate full-tensor passes. `TensorPlan.batchDot(...)` also lowers through the older `TensorOperations.dotProductChunk(...)` abstraction. These workflow/data-range concepts are separate from `GemmKernel.CHUNK`.

## Testing and observability

Provider dispatch is observable through Dropwizard metrics and `Lighter.ProviderEvent`. Batch-dot timing CSV can record provider, requested kernel/threading, dtypes, shapes, offsets, and elapsed time when enabled. Those timings characterize the exact invocation, not an abstract kernel independent of scheduling and dispatch.

### Correctness tests

Tensor2 tests include fixed and randomized fuzz cases, direct-provider parity, and Naive-oracle comparisons. Relevant examples include:

- `BatchDotProductDenseTest` and `BatchDotProductPanamaDTypeTest` for dense batch-dot coverage and supported dtype paths;
- `BatchDotProductQuantizedTest` for quantized batch-dot cases;
- `Tensor2LighterDotProductRowsFuzzTest` for row-projection cases, offsets, ranges, and dtypes;
- `Tensor2LighterStridedViewTest` and `Tensor2LighterStridedViewProviderTest` for view metadata/values and provider acceptance/rejection;
- `Tensor2LighterReshapeFuzzTest` and `Tensor2LighterTransposeTest` for reshape/transpose behavior.

Keep Panama correctness first. Compare optimized providers directly instead of relying only on Lighter fallback. Cover offsets, tails, odd/non-vector widths, row chunks, block boundaries, and quantization sidecars when relevant. GPU tests should remain present when hardware is unavailable, but report clearly when they were skipped.

### Performance tests and what they establish

`Tensor2PerformanceGateTest` replays exact fuzz invocations and compares elapsed times against five host-local historical runs. It flags measurements more than 10% above the historical maximum and retries possible outliers. It is a regression gate for those cases, not a cross-provider benchmark or a view-vs-dense comparison.

The batch-dot fuzz support constructs dense operands. Its timing CSV records operation/provider/kernel/threading and dimensions/offsets, but does not record strides or an `isView` property. Therefore the fuzz gate cannot answer whether a view is slower than materialized contiguous data.

`Tensor2ViewPerformanceCharacterizationTest` was added for the specific dense-vs-strided question. It compares dense/dense, view/dense, dense/view, and view/view BF16 Q/K heads with sequence 64, head size 256, and fused width 3072. It includes direct ROW, Lighter default dispatch, and Lighter TILED scheduling, using 3 warmups and 9 timed samples per layout.

One characterization run on Alpine Linux AArch64/QEMU produced these medians and view-to-dense ratios:

| Path | Provider | Dense/dense | One view | Both views |
| --- | --- | ---: | ---: | ---: |
| Direct `ROW` | Panama | 29.5 ms | 1.63–1.66× | 2.27–2.36× |
| Lighter default (`BATCH` → `CHUNK`) | Panama | 30.0 ms | 1.63–1.73× | 2.23–2.41× |
| Lighter `TILED` scheduling | Panama | 6.1 ms | 1.40–1.45× | 1.92× |
| Direct/default | native SIMD | 0.15–0.17 ms | within sample variability | within sample variability |
| Lighter `TILED` scheduling | native SIMD | 2.8 ms | 1.02–1.06× | 1.05× |

These figures are specific to that machine, provider build, shape, and test path; they are not performance promises. In the TILED case, the default tile is 256, so 64 output columns produce one outer tile, then a provider-threaded ROW call. That number includes scheduling/pool overhead and does not demonstrate cache-blocked GEMM. The large Panama-vs-native absolute gap is already present for dense operands; these measurements do not isolate its cause. Use profiling or generated-code inspection before attributing that gap to a specific mechanism.

## Qwen prefill motivation

Tensor2 grew from a practical Qwen prefill issue: prompt ingestion spent too much time in row-by-row work and copied windows. `BatchDotProduct` made the hot attention score multiply explicit and allowed the query row range to be passed by offset instead of copying it into a temporary buffer.

The historical smoke runs recorded in this repository moved Qwen3-4B-JQ4 500-token prefill from about 17.75 to 37 tokens/second, and Qwen3-0.6B-JQ4 from about 57 to 173 tokens/second. These are historical results from their benchmark setups, not current performance baselines. At longer contexts, causal attention still sees increasingly large prefixes; this change did not remove that algorithmic cost.

For native dtype paths see [Native SIMD kernels](native_simd_kernels.md); for model-weight encoding see [JQ4 tensor format](jq4_tensor_format.md); for the related higher-level workflow/fusion API see [TensorPlan](../tensor/tensor_plan.md).
