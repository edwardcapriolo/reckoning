package io.teknek.reckoning.tensor.operations.gpunative;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.invoke.MethodHandle;

/** Dedicated downcall binding for the Tensor2 Q4 projection ABI. */
public final class Tensor2GpuNative {
    private Tensor2GpuNative() {
    }

    private static final FunctionDescriptor CONV1D_F32_DEVICE = FunctionDescriptor.of(
            NativeGPU.C_INT,
            NativeGPU.C_LONG, NativeGPU.C_LONG, NativeGPU.C_LONG, NativeGPU.C_LONG, NativeGPU.C_LONG,
            NativeGPU.C_LONG,
            NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT,
            NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT);
    private static final MethodHandle CONV1D_F32_DEVICE_HANDLE = Linker.nativeLinker().downcallHandle(
            NativeGPU.findOrThrow("tensor2_gpu_conv1d_f32_device"), CONV1D_F32_DEVICE);

    public static int conv1dF32Device(long scratchId, long shaderId, long input, long weights, long bias, long result,
            int batch, int inputChannels, int inputLength, int outputChannels, int outputLength,
            int kernel, int stride, int padding, int dilation, int groups) {
        try {
            return (int) CONV1D_F32_DEVICE_HANDLE.invokeExact(scratchId, shaderId, input, weights, bias, result, batch,
                    inputChannels, inputLength, outputChannels, outputLength, kernel, stride, padding,
                    dilation, groups);
        } catch (Throwable e) {
            throw new AssertionError("Tensor2 GPU Conv1D downcall failed", e);
        }
    }

    private static final FunctionDescriptor BATCH_DOT = FunctionDescriptor.ofVoid(
            NativeGPU.C_LONG, NativeGPU.C_LONG, NativeGPU.C_POINTER, NativeGPU.C_POINTER,
            NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_LONG, NativeGPU.C_LONG,
            NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_POINTER, NativeGPU.C_INT,
            NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT,
            NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT);
    private static final MethodHandle BATCH_DOT_HANDLE = Linker.nativeLinker().downcallHandle(
            NativeGPU.findOrThrow("tensor2_gpu_batch_dot_i8_q4"), BATCH_DOT);
    private static final FunctionDescriptor F32_BATCH_DOT = FunctionDescriptor.ofVoid(
            NativeGPU.C_LONG, NativeGPU.C_LONG, NativeGPU.C_POINTER, NativeGPU.C_INT, NativeGPU.C_INT,
            NativeGPU.C_LONG, NativeGPU.C_LONG, NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_POINTER,
            NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT,
            NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT);
    private static final MethodHandle F32_BATCH_DOT_HANDLE = Linker.nativeLinker().downcallHandle(
            NativeGPU.findOrThrow("tensor2_gpu_batch_dot_f32_q4"), F32_BATCH_DOT);
    private static final FunctionDescriptor DEVICE_BATCH_DOT = FunctionDescriptor.of(
            NativeGPU.C_INT,
            NativeGPU.C_LONG, NativeGPU.C_LONG, NativeGPU.C_LONG, NativeGPU.C_LONG,
            NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT,
            NativeGPU.C_LONG, NativeGPU.C_LONG,
            NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT,
            NativeGPU.C_LONG, NativeGPU.C_INT,
            NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT,
            NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT, NativeGPU.C_INT);
    private static final MethodHandle DEVICE_I8_HANDLE = Linker.nativeLinker().downcallHandle(
            NativeGPU.findOrThrow("tensor2_gpu_batch_dot_i8_q4_device"), DEVICE_BATCH_DOT);
    private static final MethodHandle DEVICE_F32_HANDLE = Linker.nativeLinker().downcallHandle(
            NativeGPU.findOrThrow("tensor2_gpu_batch_dot_f32_q4_device"), DEVICE_BATCH_DOT);

    public static void batchDotI8Q4(long scratchId, long shaderId, MemorySegment input,
            MemorySegment inputScales, int inputOffset, int inputLimit, long weights,
            long weightScales, int weightOffset, int weightLimit, MemorySegment result,
            int resultOffset, int resultLimit, int resultRows, int weightRowOffset,
            int weightRows, int columns, int inputStride, int weightStride, int resultStride) {
        try {
            BATCH_DOT_HANDLE.invokeExact(scratchId, shaderId, input, inputScales, inputOffset, inputLimit,
                    weights, weightScales, weightOffset, weightLimit, result, resultOffset, resultLimit,
                    resultRows, weightRowOffset, weightRows, columns, inputStride, weightStride, resultStride);
        } catch (Throwable e) {
            throw new AssertionError("Tensor2 GPU downcall failed", e);
        }
    }

    public static void batchDotF32Q4(long scratchId, long shaderId, MemorySegment input,
            int inputOffset, int inputLimit, long weights, long weightScales, int weightOffset,
            int weightLimit, MemorySegment result, int resultOffset, int resultLimit, int resultRows,
            int weightRowOffset, int weightRows, int columns, int inputStride, int weightStride,
            int resultStride) {
        try {
            F32_BATCH_DOT_HANDLE.invokeExact(scratchId, shaderId, input, inputOffset, inputLimit, weights,
                    weightScales, weightOffset, weightLimit, result, resultOffset, resultLimit, resultRows,
                    weightRowOffset, weightRows, columns, inputStride, weightStride, resultStride);
        } catch (Throwable e) {
            throw new AssertionError("Tensor2 GPU downcall failed", e);
        }
    }

    public static int batchDotI8Q4Device(long scratchId, long shaderId, long input, long inputScales,
            int inputOffset, int inputLimit, int inputScaleOffset, int inputScaleLimit,
            long weights, long weightScales, int weightOffset, int weightLimit,
            int weightScaleOffset, int weightScaleLimit, long result, int resultOffset, int resultLimit,
            int resultRows, int weightRowOffset, int weightRows,
            int columns, int inputStride, int weightStride, int resultStride) {
        return invokeDevice(DEVICE_I8_HANDLE, scratchId, shaderId, input, inputScales, inputOffset, inputLimit,
                inputScaleOffset, inputScaleLimit, weights, weightScales, weightOffset, weightLimit,
                weightScaleOffset, weightScaleLimit, result, resultOffset, resultLimit, resultRows,
                weightRowOffset, weightRows, columns, inputStride, weightStride, resultStride);
    }

    public static int batchDotF32Q4Device(long scratchId, long shaderId, long input, long inputScales,
            int inputOffset, int inputLimit, int inputScaleOffset, int inputScaleLimit,
            long weights, long weightScales, int weightOffset, int weightLimit,
            int weightScaleOffset, int weightScaleLimit, long result, int resultOffset, int resultLimit,
            int resultRows, int weightRowOffset, int weightRows,
            int columns, int inputStride, int weightStride, int resultStride) {
        return invokeDevice(DEVICE_F32_HANDLE, scratchId, shaderId, input, inputScales, inputOffset, inputLimit,
                inputScaleOffset, inputScaleLimit, weights, weightScales, weightOffset, weightLimit,
                weightScaleOffset, weightScaleLimit, result, resultOffset, resultLimit, resultRows,
                weightRowOffset, weightRows, columns, inputStride, weightStride, resultStride);
    }

    private static int invokeDevice(MethodHandle handle, long scratchId, long shaderId, long input, long inputScales,
            int inputOffset, int inputLimit, int inputScaleOffset, int inputScaleLimit,
            long weights, long weightScales, int weightOffset, int weightLimit,
            int weightScaleOffset, int weightScaleLimit,
            long result, int resultOffset, int resultLimit, int resultRows, int weightRowOffset, int weightRows,
            int columns, int inputStride, int weightStride, int resultStride) {
        try {
            return (int) handle.invokeExact(scratchId, shaderId, input, inputScales, inputOffset, inputLimit,
                    inputScaleOffset, inputScaleLimit, weights, weightScales, weightOffset, weightLimit,
                    weightScaleOffset, weightScaleLimit, result, resultOffset, resultLimit, resultRows,
                    weightRowOffset, weightRows, columns, inputStride, weightStride, resultStride);
        } catch (Throwable e) {
            throw new AssertionError("Tensor2 GPU device downcall failed", e);
        }
    }
}
