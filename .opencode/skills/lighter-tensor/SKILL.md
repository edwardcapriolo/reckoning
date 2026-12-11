---
name: lighter-tensor
description: Use when changing or diagnosing Lighter, TensorRef, tensor2, CompositeOps, Panama, SIMD, GPU, Q4, GemmKernel ROW/CHUNK/TILED, TensorPlan chunking, or Dot In Time/GemmDit; guides provider-aware API design, correctness testing, and performance tuning.
---

# Lighter Tensor

Use this skill for Reckoning's `Lighter`/`TensorRef` tensor system. Focus on the current tensor2 path. Other tensor paths are decom and are out of scope unless the user explicitly asks about them.

The maintained technical overview is [`core/lighter_tensor2.md`](../../../core/lighter_tensor2.md). Update it when lasting Lighter architecture, supported-layout, provider, or benchmark findings change; keep this skill focused on operational guidance for future coding and diagnostics.

## Mental Model

- A tensor is an N-dimensional array whose elements share a data type. It is not a dataframe.
- `DType` includes inference-relevant types such as `F32` and `BF16`. `Q4` stores quantized values with scale sidecars; quantization is lossy and trades accuracy for lower storage/bandwidth and potentially faster computation. Inspect `Q4Layout` and the operation's actual supported layouts instead of assuming every shape is valid.
- `TensorRef` carries tensor shape, type, device, storage/view lifetime, and quantization sidecars. Check ownership, aliasing, views, and close behavior when changing storage or operations.
- `Lighter` is the tensor2 dispatch boundary and exposes operations through descriptive builder objects (a small DSL-shaped API). It centrally tries registered providers; each can explicitly return `OpSupport.Unsupported`, and dispatch records support/selection metrics. Preserve that explicit rejection and observability instead of relying on hidden provider-to-provider fallback. Verify which provider actually handles an operation—successful output alone does not prove the intended fast path ran.

### Providers

- **Panama** is the Java Vector API implementation and the production Java baseline. Use the Vector API for computation unless measured evidence shows a non-vectorized implementation is efficient. Scalar cleanup for tails is fine; a scalar hot path is not a production kernel.
- **SIMD** is the native C provider. Preserve and verify the supported x86_64 AVX-family and AArch64 NEON paths. Do not optimize only one architecture and leave another to an unexpectedly slow fallback.
- **Naive** is Java-loop reference/oracle code for correctness tests. It is too slow for inference and must not become the accidental production fallback.
- **GPU** operations require GPU-resident tensors. GPU functionality is in scope when requested; do not skip implementing it merely because this environment cannot execute GPU tests.

Inspect `TensorProviderKind`, `Lighter`, provider implementations, and provider-selection tests before relying on a dispatch assumption. Test optimized providers directly as well as through dispatch when fallback could hide an unsupported or broken fast path.

### Batch-dot kernel and chunking terminology

For `BatchDotProduct`, let `A` have shape `[M, K]` and `B` have shape `[N, K]`. The result has shape `[M, N]`; each row of `B` produces one result column. The field `rowChunkSize` counts selected rows of `B`, not rows of the result matrix.

`GemmKernel` names a provider/dispatch strategy. The names do not all identify distinct matrix-multiply algorithms:

- `BATCH` asks the provider for its batch-dot implementation.
- `ROW` computes output elements as K-length dot products, vectorizing along K. In the Panama implementation this is `RowDotProductGemmer`; the native BF16 path calls a C row-dot routine. This is not a cache-blocked matrix kernel.
- `CHUNK` divides the selected B-row/output-column range into provider-specific chunks (currently 64 rows in the Panama and native paths), then invokes a batch-dot kernel for each range. With `Threading.PROVIDER`, multiple chunks can run concurrently; one chunk means this layer adds no parallelism.
- `TILED` is orchestrated by `Lighter`, not implemented as a separate tiled microkernel in `PanamaOps`. It partitions the selected B-row/output-column range using `tileSize` (default 256), then delegates BF16-by-BF16 tiles to `ROW` and other supported tiles to `BATCH`. A sequence shorter than the default tile size produces one outer tile. `Threading.PROVIDER` is required.
- `Threading.NONE` versus `Threading.PROVIDER` is a separate execution choice from the kernel enum.

Do not conflate these with `TensorPlan` chunking. `TensorPlan.chunked(operation, offset, length)` splits a general linear range into callback work units (default split count is the plan pool's core count); `TensorPlan` fused maps execute their operations chunk-locally to improve reuse and reduce full-tensor passes. `TensorPlan.batchDot(...)` also lowers through the older `TensorOperations.dotProductChunk(...)` API. These are workflow/physical-partition concepts, not aliases for `GemmKernel.CHUNK`.

When comparing kernel paths, log the requested path and the path actually executed after `Lighter.batchDotProduct` rewrites it. For example, a BF16-by-BF16 BATCH request with F32 output is changed to CHUNK + PROVIDER by `Lighter`; with `rowChunkSize <= 64`, Panama creates one chunk and executes it serially. A direct `TensorOps.batchDotProduct` call bypasses that Lighter rewrite and its dispatch/metrics.

## Workflow And Agreement

For non-trivial work, first give the user a short, source-checked plan and get agreement before implementation. The plan should identify the operation/API, providers and dtypes involved, relevant existing tests, and a concrete before/after verification plan.

If you discover that required functionality is missing—such as a source operation used by a PyTorch or Transformers implementation—stop and discuss the gap with the user. Do not guess its semantics, substitute a plausible operation, or start a port without agreement. After agreement, use the `faithful-port` skill to compare source behavior and tests against the Java implementation.

Treat local code and tests as the first authority for project behavior. PyTorch and Hugging Face Transformers are valid references for algorithms and performance strategy: inspect the relevant source/tests and adapt their behavior to Reckoning's types, layouts, memory ownership, APIs, and supported architectures. Do not independently invent tuning strategies when an established upstream implementation is available. An upstream pattern is strong guidance, not proof that a direct copy fits this codebase.

Keep reference verification Java-first. Prefer focused Java unit/fuzz tests, benchmarks, and model traces. A small external comparison harness can be useful when it answers a specific correctness/performance question, but make it easy to launch from pytest or a shell script and avoid unnecessary Python dependencies. Do not build a large Python harness to validate a small Java change.

## API And Operation Design

- Represent operations with descriptive builder-style objects. Prefer calls such as `lighter.accumulate(new Accumulate(source).into(destination).offsetAndLength(offset, length), tags)` over long positional argument lists whose operands are easy to swap.
- Keep operand direction explicit in names and builders (`source` into `destination`, for example). Follow nearby operation-object conventions and validate required tensors, shapes, offsets, types, and ranges.
- A multi-step/fused behavior that should be one logical invocation belongs in `CompositeOps`. Inspect `CompositeOps` and `CompositeOpsProvider` before adding a new operation; provide provider acceleration and a well-defined composed path consistent with surrounding code.
- Reject an operation from a provider when it cannot perform it correctly and efficiently. Understand the next provider in dispatch and prevent a rejection chain from silently ending in Naive on an inference path.

## Performance And Tuning

Performance is part of correctness for inference kernels: a kernel can be numerically correct and still be unusable if it is orders of magnitude slower.

1. Identify the actual call path and hot operation before editing. Use existing profiling, timing, and model-shaped characterization facilities to isolate where time goes.
2. Compare realistic inference shapes and workloads, including relevant dtypes, batch/token counts, hidden dimensions, and threading. Include small cases where dispatch overhead matters as well as representative model-sized cases.
3. Check the relevant architecture-specific implementation paths: x86_64 AVX-family and AArch64 NEON. Use CI's platform jobs as correctness evidence; do not claim a local run covered architectures it did not.
4. Look to PyTorch/Transformers for proven approaches such as tiled kernels and scheduling choices. Adapt and measure across shapes and thread counts; a win on one machine or shape may regress elsewhere.
5. Do not add hidden JVM `-D` tuning switches. Tuning choices must be reachable through the relevant builder interfaces. Where several kernel/threading strategies are valid, use the existing TensorPlan / Dot In Time (`GemmDit`) adaptive-selection approach so it can measure candidates and choose for the workload, rather than adding per-model switches. Verify current APIs before extending them.
6. Separate numerical correctness from performance evidence. Record the baseline and post-change timings, shape, provider, architecture, and threading used; report noise and limitations instead of treating one noisy run as conclusive.

7. A fuzz timing CSV is not automatically a view benchmark. `BatchDotProductTestSupport` builds dense operands; its elapsed-time rows do not include view/stride identity. `Tensor2PerformanceGateTest` compares exact fuzz invocations against host-local history (five runs, with a 10% regression threshold and retries); it does not compare dense and strided operands. Add an explicit paired dense/view characterization when view overhead is the question.
8. Distinguish a provider microkernel comparison from a Lighter scheduling comparison. A direct `ROW` call does not measure `CHUNK` or `TILED`; a `TILED` measurement through Lighter may still be one outer tile and then delegate to `ROW`. State tile size and tile count, and do not call it a cache-tiled kernel unless the implementation actually blocks the matrix computation.

#### View-performance lesson

The paired BF16 Q/K view characterization and its measured medians/limitations are recorded in [`core/lighter_tensor2.md`](../../../core/lighter_tensor2.md). Keep the reusable lesson here: fuzz timing is not a view benchmark; compare dense and view operands explicitly, measure direct-provider and Lighter-dispatch paths separately, and state tile size/count. In the checked-in characterization (sequence 64, head size 256, fused width 3072, AArch64 Alpine/QEMU), Panama showed about 1.6x for one view and 2.3x for two views on the direct/default paths; native SIMD was within sample variability. These are local measurements, not portable guarantees.

## Testing Plan

Do not make a change and run zero tests. Before editing, identify the relevant tests and run the quickest existing baseline that characterizes the affected behavior. After editing, run the same tests plus focused coverage for the new behavior. State the exact test classes/commands and results to the user.

### Test Design

- Prefer parameterized JUnit tests with `@MethodSource` and descriptive display names, following existing tensor2 fuzz tests such as `Tensor2LighterReshapeFuzzTest`.
- Compare optimized providers against Naive as a test-only oracle. Also exercise Panama, native SIMD, and GPU directly when supported; do not rely only on a Lighter call that may fall through to another provider.
- Cover all relevant providers and threading/kernel candidates without creating an unbounded Cartesian product. Keep dimensions practical, but include representative model-sized shapes and targeted edge cases.
- Exercise tails and non-vector-width lengths, odd dimensions, offsets, row/column chunks, tile/block boundaries, non-divisible batch sizes, views/strides/sparse ranges where supported, and quantization sidecars/scale boundaries. Include dtype-specific tolerances and special values where the operation requires them.
- Exercise every relevant Panama Vector API machine-spec branch when the implementation exposes a way to select it. Native coverage should include AVX-family and NEON implementations through focused tests or the platform CI matrix.
- A parameterized provider test should make its candidate explicit in the test name, for example:

  ```java
  @ParameterizedTest(name = "{4} {0}->{1} rows={2} cols={3}")
  @MethodSource("reshapeCasesAndCandidates")
  void reshapeAlwaysReturnsNewTensorAndPreservesValuesWithinOutputPrecision(
          DType inputDType, DType outputDType, int rows, int columns,
          Candidate candidate, int seed) {
      // Compare candidate directly with a Naive reference.
  }
  ```

### Before/After Test Selection

Build a specific test plan for each change; do not blindly run every provider/kernel/threading permutation.

1. **Before the change:** inspect the module POM, operation implementation, candidate/provider tests, and test command conventions. Run the existing focused unit/fuzz test(s) and record the baseline behavior and duration.
2. **After the change:** rerun those tests, then run the focused parameterized fuzz/parity tests across every relevant provider. Add a small direct-provider test if existing dispatch could hide a failure.
3. **Run quick tests broadly:** if the related correctness tests finish quickly, run all relevant cases/providers rather than selecting only one favorable permutation. Keep the shape set bounded and deliberately cover edge behavior.
4. **Native changes:** run native provider tests when the library is available, and check the existing x86_64/AArch64 CI jobs for the other architecture. Call out any architecture path not exercised locally.
5. **GPU changes:** add or retain GPU tests even when they cannot run in this environment. If a relevant GPU test needs hardware/runtime support unavailable here, tell the user exactly which test remains unverified and provide the command or workflow needed for them to run it. Do not report it as passed or silently omit it.
6. **Performance changes:** run a focused benchmark/characterization and consider `Tensor2PerformanceGateTest` when its broad, persistent gate is relevant and practical. It is intentionally long-running and can be noisy; use judgment, investigate regressions it flags, and report noise rather than ignoring the gate or treating one noisy result as definitive.
7. **Model-level impact:** use Java inference tests or Dead Reckoning when the change can affect model outputs or real inference performance and that evidence answers the question. Dead Reckoning compares model execution against Transformers and records layer-by-layer deltas; it is distinct from a Lighter-vs-PyTorch kernel comparison. If no suitable comparison exists, discuss a small, easy-to-launch harness rather than creating a dependency-heavy Python framework.

The repository generally requires JDK 25. Use `MAVEN_OPTS="-XX:TieredStopAtLevel=1"` for Maven compile/test runs in this environment if the JVM's normal tiered JIT crashes. Use `-pl <module> -am` when Maven needs local snapshot dependencies, and check the relevant POM before selecting the module/command. For example, a tensor-module focused test can be run as:

```bash
MAVEN_OPTS="-XX:TieredStopAtLevel=1" mvn -pl tensor -Dtest=Tensor2LighterReshapeFuzzTest test
```

Use the actual test class names for the operation under change; do not assume this example covers native or GPU providers.

## Completion Report

Summarize the logical/API change, provider and dtype coverage, performance evidence, and exact tests run. Explicitly call out:

- any provider or architecture not exercised;
- any GPU test that the user must run;
- any upstream/source behavior that remains unported or unverified;
- relevant performance-gate warnings or noisy measurements.

Do not call a path optimized, provider-complete, or source-equivalent without evidence from direct tests and relevant measurements.
