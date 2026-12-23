package io.teknek.reckoning.tensor2;

import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.operations.gpunative.GpuOperationContext;
import io.teknek.reckoning.tensor.operations.gpunative.NativeGPU;
import io.teknek.reckoning.tensor.operations.gpunative.Tensor2GpuNative;
import io.teknek.reckoning.tensor.operations.util.NativeLibraryManager;
import io.teknek.dysfx.Either;

import java.io.IOException;
import java.io.InputStream;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.LongBuffer;
import java.util.concurrent.atomic.AtomicLong;

/** Tensor2 GPU provider for the Nemotron F32/I8 x Q4 block projection. */
public final class GpuOps implements TensorOps, AutoCloseable {
    private static final int INPUT_SCRATCH_SIZE = 1 << 24;
    private static final int RESULT_SCRATCH_SIZE = 1 << 24;
    private static final int PARAMS_SIZE = 16 * Integer.BYTES;
    private static final AtomicLong GPU_CALLS = new AtomicLong();
    private static volatile RuntimeState runtime;
    private static volatile Throwable unavailable;

    public GpuOps() {
        state();
    }

    public static boolean isAvailable() {
        try {
            state();
            return true;
        } catch (Throwable ignored) {
            return false;
        }
    }

    /** Counts successful Tensor2 GPU submissions, not provider dispatch attempts. */
    public static long gpuCalls() {
        return GPU_CALLS.get();
    }

    @Override
    public Either<OpSupport, Void> conv1d(Conv1D operation) {
        operation.validate();
        TensorRef input = operation.input();
        TensorRef weight = operation.weight();
        TensorRef output = operation.output();
        TensorRef bias = operation.bias().orElse(null);
        if (input.dType() != DType.F32 || weight.dType() != DType.F32 || output.dType() != DType.F32
                || input.dims() != 3 || weight.dims() != 3 || output.dims() != 3
                || !input.isContiguous() || !weight.isContiguous() || !output.isContiguous()
                || !"gpu".equals(input.device()) || !"gpu".equals(weight.device())
                || !"gpu".equals(output.device()) || operation.groups() <= 0) {
            return Either.Left(OpSupport.Unsupported);
        }
        synchronized (GpuOps.class) {
            try {
                RuntimeState state = state();
                try (GpuOperationContext context = GpuOperationContext.create()) {
                if (Tensor2GpuNative.conv1dF32Device(context.scratchId(), state.conv1dShaderId,
                        input.deviceHandle(), weight.deviceHandle(),
                        bias == null ? 0L : bias.deviceHandle(), output.deviceHandle(),
                        input.shape().dim(0), input.shape().dim(1), input.shape().dim(2),
                        weight.shape().dim(0), output.shape().dim(2), weight.shape().dim(2),
                        operation.stride(), operation.padding(), operation.dilation(), operation.groups()) != 0) {
                    throw new IllegalStateException("GPU Conv1D failed");
                }
                }
                GPU_CALLS.incrementAndGet();
                return Either.Right(null);
            } catch (LinkageError | RuntimeException e) {
                return Either.Left(OpSupport.Unsupported);
            }
        }
    }

    @Override
    public Either<OpSupport, Void> batchDotProduct(BatchDotProduct operation) {
        if (operation.result().dType() != DType.F32 || operation.a().dType() != DType.I8
                && operation.a().dType() != DType.F32 || operation.b().dType() != DType.Q4 || operation.a().dims() != 2
                || operation.b().dims() != 2 || operation.result().dims() != 2
                || operation.result().isView()
                || !TensorLayouts.supportsRowMajorKernel(operation.a())
                || !TensorLayouts.supportsRowMajorKernel(operation.b())
                || !TensorLayouts.supportsRowMajorKernel(operation.result())
                || operation.kernel() != GemmKernel.BATCH
                || !"gpu".equals(operation.a().device()) || !"gpu".equals(operation.b().device())
                || !"gpu".equals(operation.result().device())
                || !aligned(operation) || operation.rowChunkSize() <= 0) {
            return Either.Left(OpSupport.Unsupported);
        }
        TensorRef inputScale = operation.a().dType() == DType.I8 ? Q8Layout.scale(operation.a()) : null;
        TensorRef weightScale = Q4Layout.scale(operation.b());
        if (operation.a().dType() == DType.I8 && (inputScale == null || !"gpu".equals(inputScale.device()))
                || weightScale == null || !"gpu".equals(weightScale.device())) {
            return Either.Left(OpSupport.Unsupported);
        }

        synchronized (GpuOps.class) {
            RuntimeState state = state();
            try (GpuOperationContext context = GpuOperationContext.create()) {
            int m = operation.result().shape().first();
            int n = operation.rowChunkSize();
            int aOffset = byteOffset(operation.a(), operation.aRowOffset(), operation.aColumnOffset());
            int aLimit = byteLimit(operation.a(), operation.aRowOffset(), m, operation.aColumnOffset(),
                    operation.columnLength());
            int bOffset = byteOffset(operation.b(), operation.bRowOffset(), operation.bColumnOffset());
            int bLimit = byteLimit(operation.b(), operation.bRowOffset(), n, operation.bColumnOffset(),
                    operation.columnLength());
            int inputScaleOffset = inputScale == null ? 0
                    : scaleByteOffset(inputScale, operation.aRowOffset(), operation.aColumnOffset()
                            / Q8Layout.BLOCK_SIZE);
            int inputScaleLimit = inputScale == null ? 0
                    : scaleByteLimit(inputScale, operation.aRowOffset(), m, operation.aColumnOffset()
                            / Q8Layout.BLOCK_SIZE, operation.columnLength() / Q8Layout.BLOCK_SIZE);
            int weightScaleOffset = scaleByteOffset(weightScale, operation.bRowOffset(), operation.bColumnOffset()
                    / Q4Layout.BLOCK_SIZE);
            int weightScaleLimit = scaleByteLimit(weightScale, operation.bRowOffset(), n,
                    operation.bColumnOffset() / Q4Layout.BLOCK_SIZE,
                    operation.columnLength() / Q4Layout.BLOCK_SIZE);
            int resultOffset = operation.result().shape().sparseColumnOffset()
                    - operation.b().shape().sparseRowOffset() - operation.resultRowOffset();
            int resultLimit = Math.toIntExact(operation.result().shape().size() * (long) DType.F32.size());
            if (operation.a().dType() == DType.I8) {
                if (Tensor2GpuNative.batchDotI8Q4Device(context.scratchId(), state.i8ShaderId,
                            operation.a().deviceHandle(), inputScale.deviceHandle(), aOffset, aLimit,
                            inputScaleOffset, inputScaleLimit,
                            operation.b().deviceHandle(), weightScale.deviceHandle(), bOffset, bLimit,
                            weightScaleOffset, weightScaleLimit,
                             operation.result().deviceHandle(), resultOffset, resultLimit, m,
                             operation.bRowOffset(), n, operation.columnLength(), operation.a().stride(),
                              operation.b().stride(), operation.result().stride()) != 0) {
                    throw new IllegalStateException("GPU batch-dot failed");
                }
            } else {
                if (Tensor2GpuNative.batchDotF32Q4Device(context.scratchId(), state.f32ShaderId,
                        operation.a().deviceHandle(), 0L, aOffset, aLimit, 0, 0,
                        operation.b().deviceHandle(), weightScale.deviceHandle(), bOffset, bLimit,
                        weightScaleOffset, weightScaleLimit, operation.result().deviceHandle(), resultOffset,
                        resultLimit, m, operation.bRowOffset(), n, operation.columnLength(),
                        operation.a().stride(), operation.b().stride(), operation.result().stride()) != 0) {
                    throw new IllegalStateException("GPU batch-dot failed");
                }
            }
            GPU_CALLS.incrementAndGet();
            return Either.Right(null);
            } catch (LinkageError | RuntimeException e) {
                return Either.Left(OpSupport.Unsupported);
            }
        }
    }

    @Override
    public Either<OpSupport, Void> multiplyAccumulate(TensorRef a, TensorRef b, int offset, int length) {
        return Either.Left(OpSupport.Unsupported);
    }

    @Override
    public Either<OpSupport, Void> scale(float factor, TensorRef target, int offset, int length) {
        if (target == null || target.dType() != DType.F32 || target.dims() != 2
                || target.isView()
                || !TensorLayouts.supportsRowMajorKernel(target)
                || !"gpu".equals(target.device()) || target.deviceHandle() == 0L
                || offset < 0 || length <= 0 || offset > target.shape().last() - length
                || !Float.isFinite(factor)) {
            return Either.Left(OpSupport.Unsupported);
        }
        synchronized (GpuOps.class) {
            try {
                RuntimeState state = state();
                if (NativeGPU.tensor2_gpu_scale_f32_device(state.scaleShaderId, target.deviceHandle(), factor,
                        offset, length, target.shape().first(), target.shape().last()) != 0) {
                    throw new IllegalStateException("GPU scale failed");
                }
                GPU_CALLS.incrementAndGet();
                return Either.Right(null);
            } catch (LinkageError | RuntimeException e) {
                return Either.Left(OpSupport.Unsupported);
            }
        }
    }

    @Override
    public void close() {
        // Runtime resources are process-wide because provider instances are created per Lighter.
    }

    private static boolean aligned(BatchDotProduct operation) {
        return operation.aColumnOffset() % Q8Layout.BLOCK_SIZE == 0
                && operation.bColumnOffset() % Q4Layout.BLOCK_SIZE == 0
                && operation.columnLength() % Q4Layout.BLOCK_SIZE == 0;
    }

    private static int byteOffset(TensorRef tensor, int row, int column) {
        long offset = tensor.storageElementOffset(row, column);
        return Math.toIntExact(tensor.dType() == DType.Q4 ? offset / 2L : offset * tensor.dType().size());
    }

    private static int byteLimit(TensorRef tensor, int row, int rows, int column, int columns) {
        int lastRow = row + rows - 1;
        int lastColumn = column + columns - 1;
        long endElement = (long) tensor.storageElementOffset(lastRow, lastColumn)
                + tensor.stride(tensor.dims() - 1);
        long endBytes = tensor.dType() == DType.Q4 ? (endElement + 1) / 2
                : endElement * tensor.dType().size();
        return Math.toIntExact(endBytes);
    }

    private static int scaleByteOffset(TensorRef scale, int row, int column) {
        return Math.toIntExact((long) scale.storageElementOffset(row, column) * DType.F32.size());
    }

    private static int scaleByteLimit(TensorRef scale, int row, int rows, int column, int columns) {
        int lastRow = row + rows - 1;
        int lastColumn = column + columns - 1;
        long endElement = (long) scale.storageElementOffset(lastRow, lastColumn)
                + scale.stride(scale.dims() - 1);
        return Math.toIntExact(endElement * DType.F32.size());
    }

    private static RuntimeState state() {
        RuntimeState current = runtime;
        if (current != null) return current;
        if (unavailable != null) throw new IllegalStateException("Tensor2 GPU unavailable", unavailable);
        synchronized (GpuOps.class) {
            if (runtime != null) return runtime;
            try {
                loadLibraries();
                ByteBuffer result = ByteBuffer.allocateDirect(Long.BYTES * 3);
                LongBuffer values = result.asLongBuffer();
                NativeGPU.init_gpu(MemorySegment.ofBuffer(result));
                if (values.get(0) < 0) throw new IllegalStateException("No GPU adapter");
                long i8Shader = registerShader("/gemm_i8q4.wgsl");
                long f32Shader = registerShader("/gemm_q4.wgsl");
                long conv1dShader = registerShader("/conv1d_f32.wgsl");
                long scaleShader = registerScaleShader("/scale_f32.wgsl");
                 long scratch = NativeGPU.register_scratch_buffers(PARAMS_SIZE, INPUT_SCRATCH_SIZE,
                         RESULT_SCRATCH_SIZE);
                 if (scratch < 0) throw new IllegalStateException("GPU scratch allocation failed");
                 runtime = new RuntimeState(scratch, i8Shader, f32Shader, conv1dShader, scaleShader);
                return runtime;
            } catch (Throwable t) {
                unavailable = t;
                throw new IllegalStateException("Tensor2 GPU unavailable", t);
            }
        }
    }

    private static void loadLibraries() {
        if (!NativeLibraryManager.initialize()) {
            throw new IllegalStateException("Native runtime unavailable: " + NativeLibraryManager.reason());
        }
    }

    private static long registerShader(String resource) throws IOException {
        try (InputStream input = GpuOps.class.getResourceAsStream(resource)) {
            if (input == null) throw new IOException("Missing GPU shader " + resource);
            byte[] source = input.readAllBytes();
            ByteBuffer buffer = ByteBuffer.allocateDirect(source.length);
            buffer.put(source).flip();
            long id = NativeGPU.register_shader(MemorySegment.ofBuffer(buffer), source.length);
            if (id < 0) throw new IllegalStateException("GPU shader registration failed");
            return id;
        }
    }

    private static long registerScaleShader(String resource) throws IOException {
        try (InputStream input = GpuOps.class.getResourceAsStream(resource)) {
            if (input == null) throw new IOException("Missing GPU shader " + resource);
            byte[] source = input.readAllBytes();
            ByteBuffer buffer = ByteBuffer.allocateDirect(source.length);
            buffer.put(source).flip();
            long id = NativeGPU.tensor2_register_scale_shader(MemorySegment.ofBuffer(buffer), source.length);
            if (id < 0) throw new IllegalStateException("GPU scale shader registration failed");
            return id;
        }
    }

    private record RuntimeState(long scratchId, long i8ShaderId, long f32ShaderId,
            long conv1dShaderId, long scaleShaderId) {
    }
}
