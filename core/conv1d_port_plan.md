# Conv1D Provider-Parity Plan

Audio inference starts with a fresh provider-parity effort. Conv1D must be
correct, traceable, and performance-characterized before it becomes the
foundation for Wav2Vec2.

## Goals

- Implement Conv1D as a reusable operation in Lighter.
- Preserve the source framework's tensor shapes, weight layout, stride,
  padding, dilation, groups, bias, and output-length semantics.
- Establish a naive implementation as the correctness oracle.
- Match the performance characteristics of the neighboring PyTorch
  implementation where applicable: scaling, tiling, chunking, memory layout,
  and threading.
- Validate every provider against the same references before using Conv1D in
  an audio model.

## Provider Order

### 1. Naive oracle

Implement a simple, readable Conv1D path first. It is a test oracle, not a
production shortcut.

The oracle must cover:

- Batch dimensions
- Input and output channels
- Kernel size
- Stride
- Padding
- Dilation
- Groups
- Optional bias
- Non-divisible dimensions and tails

### 2. Source performance study

Inspect the neighboring `pytorch` implementation before writing the optimized
path. Record the relevant choices rather than guessing from generic Conv1D
implementations:

- Scaling behavior
- Tiling strategy
- Chunk sizes
- Threading strategy
- Weight and activation layout
- Reuse of sliding windows
- Allocation behavior
- Parallel work partitioning

The source behavior is the reference for both semantics and the performance
shape of the implementation.

### 3. Java/Panama implementation

Implement the production Java path in Lighter using the repository's existing
provider and tensor-operation conventions. The implementation must be
provider-backed and scalable; a scalar loop is not acceptable for the normal
path.

Compare it with the naive oracle across the full correctness matrix before
optimizing further.

### 4. Native C implementation

Implement the native provider after the Java/Panama semantics and scheduling
are established. It must use the same operation contract and pass the same
provider-parity tests.

### 5. Dawn/WebGPU implementation

Implement the Dawn provider using the same Conv1D contract, tensor layout, and
shape rules. GPU execution must be compared with the Java/Panama result, not
only with final model output.

## Tests

Add correctness tests for every provider and include fuzz coverage for:

- Random valid shapes
- Single and multiple batches
- Odd dimensions
- Kernel tails
- Strides greater than one
- Padding boundaries
- Dilation
- Grouped channels
- Optional bias
- Short inputs and minimum valid lengths
- Non-divisible thread and tile sizes

Tests must compare:

```text
naive oracle
  vs Java/Panama
  vs native C
  vs Dawn/WebGPU
```

The tests should check output shapes, values, edge behavior, and error
validation. Tolerances must be explicit and appropriate for the provider
dtype.

## Python Reference Generation

Generate Python scripts that reproduce deterministic Conv1D inputs and outputs
using the source framework. Reference artifacts should include:

- Input tensors
- Weights
- Biases
- Operation configuration
- Expected output tensors
- Dtype and tolerance metadata

The scripts must make it possible to reproduce a failing case outside the Java
test runner and compare named intermediate tensors directly.

## Performance Evidence

Record performance only after correctness is established. Characterize:

- Small model-like shapes
- Real Wav2Vec2 frontend shapes
- Different sequence lengths
- Different channel counts
- Provider selection
- Allocation and temporary-buffer behavior
- Thread scaling
- Tile and chunk choices

Do not declare Conv1D production-ready based only on a passing unit test.

## Wav2Vec2 Boundary

Conv1D is a tensor operation, not an audio-package neural-network class.
Wav2Vec2-specific classes will configure and compose it, including:

- The seven waveform frontend convolutions
- The grouped positional convolution
- Source-compatible padding correction
- Source-compatible weight normalization

The Wav2Vec2 model should not be built on an uncharacterized, slow Conv1D
implementation. Each provider must have correctness and performance evidence
before the next audio component depends on it.

## Current Implementation Status

- Tensor2 operation descriptor and shape validation: implemented.
- Naive F32 CPU oracle: implemented.
- Panama F32 CPU path with vectorized kernel accumulation: implemented.
- Lighter dispatch and provider metrics: implemented.
- Direct and dispatch parity tests: implemented.
- PyTorch reference generator: implemented at
  `core/scripts/conv1d_reference.py`.
- Native SIMD provider: implemented for F32 dense Conv1D.
- Dawn/WebGPU provider: not implemented yet.

The Dawn item remains open. It must not be reported as provider complete until
its direct provider path and parity tests exist.

## Test Programs

### `tensor/src/test/.../Conv1DTest.java`

Focused tensor correctness tests. They compare the naive oracle with Panama
and Lighter dispatch and cover:

- Batches
- Groups
- Stride
- Padding
- Dilation
- Shape validation
- Output-length arithmetic

### `native/src/test/.../NativeConv1DTest.java`

Direct native-provider parity test. It compares native C output with the naive
Java oracle using the native runtime and real rank-3 tensors.

### `core/scripts/conv1d_reference.py`

Generates deterministic PyTorch Conv1D inputs, weights, bias, configuration,
and output tensors for source-to-Reckoning correctness comparisons.

### `core/scripts/conv1d_performance.py`

Benchmarks the seven real Wav2Vec2 frontend convolutions in PyTorch. It uses
16 kHz audio shapes, reports per-layer and full-stack latency, and writes a
JSON report with mean, p50, p95, p99, and calls per second.

### `native/src/test/.../Conv1DPerformanceTest.java`

Quick provider characterization using the real Wav2Vec2 frontend shape:

```text
[1, 1, 16000] -> [1, 512, 49]
```

It reports per-layer and full-stack timings for Panama and native SIMD. This
is useful for fast iteration, but it is not the final benchmark because it is
JUnit-based and uses one JVM process.

### `native/src/test/.../Conv1DJmhBenchmark.java`

JMH benchmark for the reusable seven-layer stack. It uses forked JVMs,
controlled warmups, repeated measurement iterations, and provider parameters.
Run it with the explicit test classpath described in the project session notes.

## Measured Results

The PyTorch realistic-shape baseline is approximately:

```text
seven-layer stack: 4.8 ms
input: [1, 1, 16000]
output: [1, 512, 49]
```

The current macOS ARM measurements are approximately:

| Provider | Full stack | Relative to PyTorch |
|---|---:|---:|
| PyTorch | 4.8 ms | 1.0x |
| Native SIMD + Accelerate | 11-12 ms | about 2.5x slower |
| Panama Java, prepared JMH path | 411 ms/op | about 86x slower |

### PyTorch CPU versus MPS

The PyTorch scripts were run with synchronized MPS timings and the same
Wav2Vec2 frontend shape. The one-second input is 16,000 samples; the
ten-second input is 160,000 samples.

| Duration | Input | Output | PyTorch CPU, 8 threads | PyTorch MPS |
|---|---|---|---:|---:|
| 1 second | `[1, 1, 16000]` | `[1, 512, 49]` | ~4.8 ms | 4.75 ms |
| 10 seconds | `[1, 1, 160000]` | `[1, 512, 499]` | 35.05 ms | 23.16 ms |

For the longer ten-second input, MPS is approximately 1.5x faster than the
eight-thread CPU run. The one-second workload is too small to show a
meaningful MPS advantage.

The first Dawn GPU result was approximately 38.5 ms for the one-second input.
A ten-second Dawn measurement is still required before making a GPU-to-GPU
comparison.

The native result is close enough to continue investigating, but is not yet
claimed as parity. Panama remains an open performance problem.

## Source Findings

The PyTorch source was traced in the neighboring `pytorch` directory rather
than reconstructed from memory:

```text
aten/src/ATen/native/Convolution.cpp
  conv1d_symint
  expand 1D input/weight to 2D
  select CPU backend

aten/src/ATen/native/ConvolutionMM2d.cpp
  compute_columns2d
  cpublas::gemm

aten/src/ATen/native/CPUBlas.cpp
  cpublas::gemm
  cblas_sgemm / platform BLAS backend
```

For the measured shape, PyTorch's CPU path uses the 1D-to-2D conversion,
im2col, and SGEMM. On macOS, the native parity path uses Accelerate's
`cblas_sgemm`. The non-macOS fallback uses Reckoning's existing tiled
`gemm_f32` implementation.

## SIMD Work Completed

- Reused the existing C im2col-to-GEMM shape instead of keeping a scalar
  convolution loop.
- Added the native Conv1D operation through the existing FFM provider boundary.
- On macOS, routed dense F32 Conv1D to Accelerate `cblas_sgemm`, matching the
  PyTorch `cpublas::gemm` backend.
- On other platforms, routed dense F32 Conv1D to the existing tiled native
  `gemm_f32` kernel.
- Added direct native-vs-naive correctness coverage.

The native path improved from roughly 3 seconds to roughly 11-12 ms on the
measured macOS ARM shape after using the actual BLAS backend.

## Panama Work Completed

- Lowered dense Conv1D to im2col plus GEMM.
- Added Vector API accumulation across multiple output channels so each input
  vector is reused by a four-output microkernel.
- Added two-dimensional row/output-channel tiling experiments.
- Added reusable prepared plans that flatten weights once and reuse im2col and
  GEMM workspaces.
- Added JMH measurements to separate JVM warmup effects from the quick JUnit
  characterization.

The prepared plan reduced the clean Panama JMH result from approximately 456
ms/op to approximately 411 ms/op. It is still not close to PyTorch, so this
work is not complete.

## Rules For Future Work

- Do not write scalar loops for the production provider path. Scalar code is
  allowed only for the naive correctness oracle and unavoidable tails.
- Do not port PyTorch from memory. Read the actual files under `../pytorch`,
  trace dispatch, identify the selected backend, and record the source method
  and line range before implementing.
- Do not assume the generic PyTorch operation is the kernel. Trace through
  backend selection to the actual CPU, native, BLAS, or GPU implementation.
- Do not replace a source BLAS/GEMM path with a plausible dot-product loop.
- Do not use per-forward weight flattening or workspace allocation when the
  source module owns persistent weights or backend packing.
- Do not create one task per tiny tile on every forward. Measure task granularity
  and use the provider's bounded scheduling model.
- Do not call a provider SIMD because it is in the SIMD provider class. Directly
  verify that the Conv1D implementation uses vector or BLAS kernels.
- Do not use JUnit wall-clock timings as final performance evidence. Use JMH
  with forked JVMs, warmups, repeated iterations, and allocation/stack profiles.
- Do not compare providers with different lifecycle assumptions. Match weight
  preparation, workspace reuse, thread count, input shape, and warmup policy.
- Do not move on to Wav2Vec2 layers until correctness and performance evidence
  exists for the Conv1D provider being used.
- Do not claim faithful or production-ready status while a provider is still
  materially slower than the source path without an explicit documented reason.
