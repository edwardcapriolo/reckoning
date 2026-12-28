package io.teknek.reckoning.tensor2;

// DO NOT IMPLEMENT JAVA LOOPS IN THIS PROVIDER PERIOD

import com.google.common.base.Preconditions;
import io.teknek.reckoning.DType;
import io.teknek.dysfx.Either;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.ShortVector;
import jdk.incubator.vector.VectorMask;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

import java.nio.ByteOrder;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.ForkJoinTask;
import net.jafama.FastMath;

class PanamaOps implements TensorOps, CompositeOpsProvider {
    private static final int MAX_REDUCTION_TASK_ELEMENTS = 32 * 1024;
    private final ForkJoinPool providerPool;

    PanamaOps() {
        this(ForkJoinPool.commonPool());
    }

    PanamaOps(ForkJoinPool providerPool) {
        this.providerPool = java.util.Objects.requireNonNull(providerPool, "providerPool");
    }

    @Override
    public Either<OpSupport, Void> conv1d(Conv1D operation) {
        operation.validate();
        TensorRef input = operation.input();
        TensorRef weight = operation.weight();
        TensorRef output = operation.output();
        if (!"cpu".equals(input.device()) || input.dType() != DType.F32
                || weight.dType() != DType.F32 || output.dType() != DType.F32
                || input.shape().isSparse() || weight.shape().isSparse() || output.shape().isSparse()
                || !input.isContiguous() || !weight.isContiguous() || !output.isContiguous()) {
            return Either.Left(OpSupport.Unsupported);
        }
        if (operation.groups() == 1) {
            return conv1dDenseF32(operation);
        }
        int batch = input.shape().dim(0);
        int inputChannels = input.shape().dim(1);
        int inputLength = input.shape().dim(2);
        int outputChannels = weight.shape().dim(0);
        int kernel = weight.shape().dim(2);
        int outputLength = output.shape().dim(2);
        int groups = operation.groups();
        int inputChannelsPerGroup = inputChannels / groups;
        int outputChannelsPerGroup = outputChannels / groups;
        TensorRef bias = operation.bias().orElse(null);
        int inputTimeStride = input.stride(2);
        int weightKernelStride = weight.stride(2);
        for (int b = 0; b < batch; b++) {
            for (int outputChannel = 0; outputChannel < outputChannels; outputChannel++) {
                int group = outputChannel / outputChannelsPerGroup;
                for (int outputTime = 0; outputTime < outputLength; outputTime++) {
                    float sum = bias == null ? 0.0f : bias.get(0, outputChannel);
                    int inputStart = outputTime * operation.stride() - operation.padding();
                    boolean fullyInside = inputStart >= 0
                            && inputStart + (kernel - 1) * operation.dilation() < inputLength
                            && operation.dilation() == 1;
                    for (int inputChannel = 0; inputChannel < inputChannelsPerGroup; inputChannel++) {
                        int sourceChannel = group * inputChannelsPerGroup + inputChannel;
                        if (fullyInside) {
                            long inputOffset = input.memorySegmentOffset(input.storageElementOffset(
                                    b, sourceChannel, inputStart));
                            long weightOffset = weight.memorySegmentOffset(weight.storageElementOffset(
                                    outputChannel, inputChannel, 0));
                            FloatVector accumulator = FloatVector.zero(F32_SPECIES);
                            int kernelVectorEnd = F32_SPECIES.loopBound(kernel);
                            int kernelIndex = 0;
                            for (; kernelIndex < kernelVectorEnd; kernelIndex += F32_SPECIES.length()) {
                                FloatVector inputValues = FloatVector.fromMemorySegment(F32_SPECIES,
                                        input.memorySegment(), inputOffset + (long) kernelIndex * inputTimeStride * 4L,
                                        ByteOrder.LITTLE_ENDIAN);
                                FloatVector weightValues = FloatVector.fromMemorySegment(F32_SPECIES,
                                        weight.memorySegment(), weightOffset + (long) kernelIndex * weightKernelStride * 4L,
                                        ByteOrder.LITTLE_ENDIAN);
                                accumulator = accumulator.add(inputValues.mul(weightValues));
                            }
                            sum += accumulator.reduceLanes(VectorOperators.ADD);
                            for (; kernelIndex < kernel; kernelIndex++) {
                                sum += input.get(b, sourceChannel, inputStart + kernelIndex)
                                        * weight.get(outputChannel, inputChannel, kernelIndex);
                            }
                        } else {
                            for (int kernelIndex = 0; kernelIndex < kernel; kernelIndex++) {
                                int sourceTime = inputStart + kernelIndex * operation.dilation();
                                if (sourceTime >= 0 && sourceTime < inputLength) {
                                    sum += input.get(b, sourceChannel, sourceTime)
                                            * weight.get(outputChannel, inputChannel, kernelIndex);
                                }
                            }
                        }
                    }
                    output.set(sum, b, outputChannel, outputTime);
                }
            }
        }
        return Either.Right(null);
    }

    /** Lowers dense Conv1D to the provider's optimized batch GEMM path. */
    private Either<OpSupport, Void> conv1dDenseF32(Conv1D operation) {
        TensorRef input = operation.input();
        TensorRef weight = operation.weight();
        TensorRef output = operation.output();
        int batch = input.shape().dim(0);
        int inputChannels = input.shape().dim(1);
        int inputLength = input.shape().dim(2);
        int outputChannels = weight.shape().dim(0);
        int outputLength = output.shape().dim(2);
        int kernel = weight.shape().dim(2);
        int columns = inputChannels * kernel;
        int rows = batch * outputLength;
        Lighter allocator = new Lighter();
        TensorRef patches = operation.patchWorkspace().orElse(null);
        TensorRef flatWeight = operation.packedWeight().orElse(null);
        TensorRef gemmOutput = operation.gemmWorkspace().orElse(null);
        boolean ownPatches = patches == null;
        boolean ownFlatWeight = flatWeight == null;
        boolean ownGemmOutput = gemmOutput == null;
        try {
            if (ownPatches) patches = allocator.allocate(DType.F32,
                    io.teknek.reckoning.tensor.TensorShape.of(rows, columns));
            if (ownFlatWeight) flatWeight = allocator.allocate(DType.F32,
                    io.teknek.reckoning.tensor.TensorShape.of(outputChannels, columns));
            if (ownGemmOutput) gemmOutput = allocator.allocate(DType.F32,
                    io.teknek.reckoning.tensor.TensorShape.of(rows, outputChannels));
            for (int batchIndex = 0; batchIndex < batch; batchIndex++) {
                for (int outputTime = 0; outputTime < outputLength; outputTime++) {
                    int row = batchIndex * outputLength + outputTime;
                    int inputStart = outputTime * operation.stride() - operation.padding();
                    for (int inputChannel = 0; inputChannel < inputChannels; inputChannel++) {
                        for (int kernelIndex = 0; kernelIndex < kernel; kernelIndex++) {
                            int sourceTime = inputStart + kernelIndex * operation.dilation();
                            float value = sourceTime >= 0 && sourceTime < inputLength
                                    ? input.get(batchIndex, inputChannel, sourceTime) : 0.0f;
                            patches.set(value, row, inputChannel * kernel + kernelIndex);
                        }
                    }
                }
            }
            if (ownFlatWeight) {
                for (int outputChannel = 0; outputChannel < outputChannels; outputChannel++) {
                    for (int column = 0; column < columns; column++) {
                        int inputChannel = column / kernel;
                        int kernelIndex = column % kernel;
                        flatWeight.set(weight.get(outputChannel, inputChannel, kernelIndex), outputChannel, column);
                    }
                }
            }
            tiledF32Gemm(patches, flatWeight, gemmOutput, rows, outputChannels, columns);
            TensorRef bias = operation.bias().orElse(null);
            for (int batchIndex = 0; batchIndex < batch; batchIndex++) {
                for (int outputChannel = 0; outputChannel < outputChannels; outputChannel++) {
                    float biasValue = bias == null ? 0.0f : bias.get(0, outputChannel);
                    for (int outputTime = 0; outputTime < outputLength; outputTime++) {
                        output.set(gemmOutput.get(batchIndex * outputLength + outputTime, outputChannel)
                                        + biasValue,
                                batchIndex, outputChannel, outputTime);
                    }
                }
            }
            return Either.Right(null);
        } finally {
            if (ownPatches) patches.close();
            if (ownFlatWeight) flatWeight.close();
            if (ownGemmOutput) gemmOutput.close();
        }
    }

    /** Two-dimensional tile scheduler for dense F32 Conv1D lowering. */
    private void tiledF32Gemm(TensorRef a, TensorRef b, TensorRef result,
            int rows, int outputColumns, int inner) {
        int rowTile = 64;
        int columnTile = 64;
        int rowTiles = (rows + rowTile - 1) / rowTile;
        int columnTiles = (outputColumns + columnTile - 1) / columnTile;
        ForkJoinTask<?>[] tasks = new ForkJoinTask<?>[rowTiles * columnTiles];
        int task = 0;
        for (int rowStart = 0; rowStart < rows; rowStart += rowTile) {
            int rowEnd = Math.min(rows, rowStart + rowTile);
            for (int columnStart = 0; columnStart < outputColumns; columnStart += columnTile) {
                int tileRowStart = rowStart;
                int tileRowEnd = rowEnd;
                int tileColumnStart = columnStart;
                int tileColumnEnd = Math.min(outputColumns, columnStart + columnTile);
                tasks[task++] = providerPool.submit(() -> {
                    for (int row = tileRowStart; row < tileRowEnd; row++) {
                        tiledRowF32(a, b, result, row, tileColumnStart, tileColumnEnd, inner);
                    }
                });
            }
        }
        for (ForkJoinTask<?> work : tasks) work.join();
    }

    private static void tiledRowF32(TensorRef a, TensorRef b, TensorRef result, int row,
            int columnStart, int columnEnd, int inner) {
        Tensor aTensor = a.underlying();
        Tensor bTensor = b.underlying();
        int column = columnStart;
        for (; column + 4 <= columnEnd; column += 4) {
            FloatVector sum0 = FloatVector.zero(F32_SPECIES);
            FloatVector sum1 = FloatVector.zero(F32_SPECIES);
            FloatVector sum2 = FloatVector.zero(F32_SPECIES);
            FloatVector sum3 = FloatVector.zero(F32_SPECIES);
            int k = 0;
            int upper = F32_SPECIES.loopBound(inner);
            for (; k < upper; k += F32_SPECIES.length()) {
                FloatVector av = FloatVector.fromMemorySegment(F32_SPECIES, aTensor.getMemorySegment(),
                        memoryOffset(a, row, k), ByteOrder.LITTLE_ENDIAN);
                sum0 = av.fma(FloatVector.fromMemorySegment(F32_SPECIES, bTensor.getMemorySegment(),
                        memoryOffset(b, column, k), ByteOrder.LITTLE_ENDIAN), sum0);
                sum1 = av.fma(FloatVector.fromMemorySegment(F32_SPECIES, bTensor.getMemorySegment(),
                        memoryOffset(b, column + 1, k), ByteOrder.LITTLE_ENDIAN), sum1);
                sum2 = av.fma(FloatVector.fromMemorySegment(F32_SPECIES, bTensor.getMemorySegment(),
                        memoryOffset(b, column + 2, k), ByteOrder.LITTLE_ENDIAN), sum2);
                sum3 = av.fma(FloatVector.fromMemorySegment(F32_SPECIES, bTensor.getMemorySegment(),
                        memoryOffset(b, column + 3, k), ByteOrder.LITTLE_ENDIAN), sum3);
            }
            float scalar0 = sum0.reduceLanes(VectorOperators.ADD);
            float scalar1 = sum1.reduceLanes(VectorOperators.ADD);
            float scalar2 = sum2.reduceLanes(VectorOperators.ADD);
            float scalar3 = sum3.reduceLanes(VectorOperators.ADD);
            for (; k < inner; k++) {
                float value = aTensor.get(row, k);
                scalar0 += value * bTensor.get(column, k);
                scalar1 += value * bTensor.get(column + 1, k);
                scalar2 += value * bTensor.get(column + 2, k);
                scalar3 += value * bTensor.get(column + 3, k);
            }
            result.set(scalar0, row, column);
            result.set(scalar1, row, column + 1);
            result.set(scalar2, row, column + 2);
            result.set(scalar3, row, column + 3);
        }
        for (; column < columnEnd; column++) {
            result.set(dotF32(a, b, row, column, inner), row, column);
        }
    }

    private static float dotF32(TensorRef a, TensorRef b, int aRow, int bRow, int length) {
        Tensor aTensor = a.underlying();
        Tensor bTensor = b.underlying();
        FloatVector accumulator = FloatVector.zero(F32_SPECIES);
        int column = 0;
        int upper = F32_SPECIES.loopBound(length);
        for (; column < upper; column += F32_SPECIES.length()) {
            FloatVector av = FloatVector.fromMemorySegment(F32_SPECIES, aTensor.getMemorySegment(),
                    memoryOffset(a, aRow, column), ByteOrder.LITTLE_ENDIAN);
            FloatVector bv = FloatVector.fromMemorySegment(F32_SPECIES, bTensor.getMemorySegment(),
                    memoryOffset(b, bRow, column), ByteOrder.LITTLE_ENDIAN);
            accumulator = av.fma(bv, accumulator);
        }
        float sum = accumulator.reduceLanes(VectorOperators.ADD);
        for (; column < length; column++) {
            sum += aTensor.get(aRow, column) * bTensor.get(bRow, column);
        }
        return sum;
    }

    @Override
    public Either<OpSupport, Void> sigmoid(TensorRef target) {
        if (!TensorLayouts.supportsCpuRowMajorKernel(target)) {
            return Either.Left(OpSupport.Unsupported);
        }
        if (target.dType() == DType.BF16) {
            sigmoidBf16(target);
            return Either.Right(null);
        }
        if (target.dType() != DType.F32) {
            return Either.Left(OpSupport.Unsupported);
        }
        MemorySegment memory = target.memorySegment();
        int columns = target.shape().last();
        int upper = F32_SPECIES.loopBound(columns);
        FloatVector ones = FloatVector.broadcast(F32_SPECIES, 1.0f);
        for (int row = 0; row < target.shape().first(); row++) {
            long base = target.memorySegmentOffset(target.shape().getOffset(row, 0));
            for (int column = 0; column < upper; column += F32_SPECIES.length()) {
                long address = base + (long) column * Float.BYTES;
                FloatVector values = FloatVector.fromMemorySegment(F32_SPECIES, memory, address,
                        ByteOrder.LITTLE_ENDIAN);
                ones.div(values.neg().lanewise(VectorOperators.EXP).add(ones))
                        .intoMemorySegment(memory, address, ByteOrder.LITTLE_ENDIAN);
            }
            if (upper < columns) {
                VectorMask<Float> mask = F32_SPECIES.indexInRange(upper, columns);
                long address = base + (long) upper * Float.BYTES;
                FloatVector values = FloatVector.fromMemorySegment(F32_SPECIES, memory, address,
                        ByteOrder.LITTLE_ENDIAN, mask);
                ones.div(values.neg().lanewise(VectorOperators.EXP).add(ones))
                        .intoMemorySegment(memory, address, ByteOrder.LITTLE_ENDIAN, mask);
            }
        }
        return Either.Right(null);
    }

    private void sigmoidBf16(TensorRef target) {
        int columns = target.shape().last();
        int upper = F32_BF16_SPECIES.loopBound(columns);
        FloatVector ones = FloatVector.broadcast(F32_BF16_SPECIES, 1.0f);
        for (int row = 0; row < target.shape().first(); row++) {
            for (int column = 0; column < upper; column += F32_BF16_SPECIES.length()) {
                FloatVector values = bf16Vector(target, row, column);
                FloatVector result = ones.div(values.neg().lanewise(VectorOperators.EXP).add(ones));
                storeBf16Vector(target, row, column, result);
            }
            for (int column = upper; column < columns; column++) {
                float value = target.get(row, column);
                target.set((float) (1.0 / (1.0 + FastMath.exp(-value))), row, column);
            }
        }
    }

    @Override
    public Either<OpSupport, Void> headwiseMultiply(HeadwiseMultiply operation) {
        TensorRef target = operation.target();
        TensorRef gates = operation.gates();
        if (!TensorLayouts.supportsCpuRowMajorKernel(target)
                || !TensorLayouts.supportsCpuRowMajorKernel(gates)) {
            return Either.Left(OpSupport.Unsupported);
        }
        if (target.dType() == DType.BF16 && gates.dType() == DType.BF16) {
            headwiseMultiplyBf16(operation);
            return Either.Right(null);
        }
        if (target.dType() != DType.F32 || gates.dType() != DType.F32) return Either.Left(OpSupport.Unsupported);
        int headSize = operation.headSize();
        int upper = F32_SPECIES.loopBound(headSize);
        for (int row = 0; row < target.shape().first(); row++) {
            for (int head = 0; head < operation.heads(); head++) {
                FloatVector gate = FloatVector.broadcast(F32_SPECIES, gates.get(row, head));
                long base = target.memorySegmentOffset(target.shape().getOffset(row, head * headSize));
                for (int column = 0; column < upper; column += F32_SPECIES.length()) {
                    long address = base + (long) column * Float.BYTES;
                    FloatVector values = FloatVector.fromMemorySegment(F32_SPECIES, target.memorySegment(),
                            address, ByteOrder.LITTLE_ENDIAN);
                    values.mul(gate).intoMemorySegment(target.memorySegment(), address, ByteOrder.LITTLE_ENDIAN);
                }
                if (upper < headSize) {
                    VectorMask<Float> mask = F32_SPECIES.indexInRange(upper, headSize);
                    long address = base + (long) upper * Float.BYTES;
                    FloatVector values = FloatVector.fromMemorySegment(F32_SPECIES, target.memorySegment(),
                            address, ByteOrder.LITTLE_ENDIAN, mask);
                    values.mul(gate).intoMemorySegment(target.memorySegment(), address,
                            ByteOrder.LITTLE_ENDIAN, mask);
                }
            }
        }
        return Either.Right(null);
    }

    private void headwiseMultiplyBf16(HeadwiseMultiply operation) {
        TensorRef target = operation.target();
        int headSize = operation.headSize();
        int upper = F32_BF16_SPECIES.loopBound(headSize);
        for (int row = 0; row < target.shape().first(); row++) {
            for (int head = 0; head < operation.heads(); head++) {
                FloatVector gate = FloatVector.broadcast(F32_BF16_SPECIES, operation.gates().get(row, head));
                int offset = head * headSize;
                for (int column = 0; column < upper; column += F32_BF16_SPECIES.length()) {
                    FloatVector values = bf16Vector(target, row, offset + column).mul(gate);
                    storeBf16Vector(target, row, offset + column, values);
                }
                for (int column = upper; column < headSize; column++) {
                    int index = offset + column;
                    target.set(target.get(row, index) * operation.gates().get(row, head), row, index);
                }
            }
        }
    }

    private void storeBf16Vector(TensorRef target, int row, int column, FloatVector values) {
        storeBf16Vector(target, memoryOffset(target, row, column), values);
    }

    private void storeBf16Vector(TensorRef target, long address, FloatVector values) {
        ShortVector encoded = (ShortVector) roundFloatBitsToBf16(values.reinterpretAsInts())
                .lanewise(VectorOperators.LSHR, 16)
                .convertShape(VectorOperators.I2S, BF16_SPECIES, 0);
        encoded.intoMemorySegment(target.memorySegment(), address, ByteOrder.LITTLE_ENDIAN);
    }

    @Override
    public boolean supportsGemmAccumulate(GemmAccumulate operation) {
        return (operation.target().dType() == DType.F32 || operation.target().dType() == DType.BF16)
                && TensorLayouts.supportsCpuRowMajorKernel(operation.target())
                && TensorLayouts.supportsCpuRowMajorKernel(operation.left())
                && TensorLayouts.supportsCpuRowMajorKernel(operation.right())
                && operation.target().dType() == operation.left().dType()
                && operation.target().dType() == operation.right().dType()
                && operation.target().shape().first() == operation.left().shape().first()
                && operation.target().shape().last() == operation.right().shape().first()
                && operation.left().shape().last() == operation.right().shape().last();
    }

    @Override
    public Either<OpSupport, Void> gemmAccumulate(GemmAccumulate operation) {
        if (!supportsGemmAccumulate(operation)) return Either.Left(OpSupport.Unsupported);
        if (operation.target().dType() == DType.BF16) {
            gemmAccumulateBf16(operation);
            return Either.Right(null);
        }
        TensorRef target = operation.target();
        TensorRef left = operation.left();
        TensorRef right = operation.right();
        int rows = target.shape().first();
        int columns = target.shape().last();
        int inner = left.shape().last();
        parallelRows(left, row -> {
            for (int column = 0; column < columns; column++) {
                FloatVector sum = FloatVector.zero(F32_SPECIES);
                int k = 0;
                int upper = F32_SPECIES.loopBound(inner);
                for (; k < upper; k += F32_SPECIES.length()) {
                    FloatVector leftValues = FloatVector.fromMemorySegment(F32_SPECIES, left.memorySegment(),
                            memoryOffset(left, row, k), ByteOrder.LITTLE_ENDIAN);
                    FloatVector rightValues = FloatVector.fromMemorySegment(F32_SPECIES, right.memorySegment(),
                            memoryOffset(right, column, k), ByteOrder.LITTLE_ENDIAN);
                    sum = leftValues.fma(rightValues, sum);
                }
                float value = sum.reduceLanes(VectorOperators.ADD);
                for (; k < inner; k++) value += left.get(row, k) * right.get(column, k);
                target.set(target.get(row, column) + operation.scale() * value, row, column);
            }
        });
        return Either.Right(null);
    }

    private void gemmAccumulateBf16(GemmAccumulate operation) {
        TensorRef target = operation.target();
        TensorRef left = operation.left();
        TensorRef right = operation.right();
        int rows = target.shape().first();
        int columns = target.shape().last();
        int inner = left.shape().last();
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < columns; column++) {
                FloatVector sum = FloatVector.zero(F32_BF16_SPECIES);
                int k = 0;
                int upper = F32_BF16_SPECIES.loopBound(inner);
                for (; k < upper; k += F32_BF16_SPECIES.length()) {
                    sum = bf16Vector(left, row, k).fma(bf16Vector(right, column, k), sum);
                }
                float value = sum.reduceLanes(VectorOperators.ADD);
                for (; k < inner; k++) value += left.get(row, k) * right.get(column, k);
                target.set(target.get(row, column) + operation.scale() * value, row, column);
            }
        }
    }

    @Override
    public Either<OpSupport, Void> sum(TensorRef input, int row, int offset, int length, TensorRef output) {
        if (!TensorLayouts.supportsCpuRowMajorKernel(input)
                || !TensorLayouts.supportsCpuRowMajorKernel(output)) {
            return Either.Left(OpSupport.Unsupported);
        }
        if (input.dType() != DType.F32) {
            return Either.Left(OpSupport.Unsupported);
        }
        Preconditions.checkArgument(input.dims() == 2, "sum expects a 2D input");
        Preconditions.checkArgument(output.shape().first() == 1 && output.shape().last() == 1,
                "sum output must have shape [1, 1]");
        Preconditions.checkArgument(output.dType() == DType.F32, "sum output must be F32");
        Preconditions.checkArgument(row >= 0 && row < input.shape().first(), "sum row out of bounds");
        Preconditions.checkArgument(offset >= 0 && length > 0 && offset + length <= input.shape().last(),
                "sum window out of bounds");
        int i = offset;
        int upperBound = offset + F32_SPECIES.loopBound(length);
        FloatVector sum = FloatVector.zero(F32_SPECIES);
        for (; i < upperBound; i += F32_SPECIES.length()) {
            sum = sum.add(FloatVector.fromMemorySegment(F32_SPECIES, input.memorySegment(),
                    memoryOffset(input, row, i), ByteOrder.LITTLE_ENDIAN));
        }
        float result = sum.reduceLanes(VectorOperators.ADD);
        for (; i < offset + length; i++) {
            result += input.get(row, i);
        }
        output.set(result, 0, 0);
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> exp(TensorRef input, TensorRef output, int offset, int length) {
        Preconditions.checkArgument(input.shape().equals(output.shape()), "Input and output shapes must match");
        Preconditions.checkArgument(offset >= 0 && length >= 0 && offset + length <= input.shape().last(),
                "exp window out of bounds");
        for (int row = 0; row < input.shape().first(); row++) {
            for (int column = offset; column < offset + length; column++) {
                output.set((float) FastMath.exp(input.get(row, column)), row, column);
            }
        }
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> neg(TensorRef input, TensorRef output) {
        if (!TensorLayouts.supportsCpuRowMajorKernel(input)
                || !TensorLayouts.supportsCpuRowMajorKernel(output)) {
            return Either.Left(OpSupport.Unsupported);
        }
        if (input.dType() != output.dType()
                || (input.dType() != DType.F32 && input.dType() != DType.BF16)) {
            return Either.Left(OpSupport.Unsupported);
        }
        Preconditions.checkArgument(input.dims() == 2 && output.dims() == 2,
                "neg expects 2D tensors");
        Preconditions.checkArgument(input.shape().equals(output.shape()),
                "Input and output shapes must match");
        if (input.dType() == DType.BF16) {
            negBf16(input, output);
        } else {
            negF32(input, output);
        }
        return Either.Right(null);
    }

    private void negF32(TensorRef input, TensorRef output) {
        int columns = input.shape().last();
        int upper = F32_SPECIES.loopBound(columns);
        for (int row = 0; row < input.shape().first(); row++) {
            for (int column = 0; column < upper; column += F32_SPECIES.length()) {
                long inputAddress = memoryOffset(input, row, column);
                long outputAddress = memoryOffset(output, row, column);
                FloatVector.fromMemorySegment(F32_SPECIES, input.memorySegment(), inputAddress,
                                ByteOrder.LITTLE_ENDIAN)
                        .neg()
                        .intoMemorySegment(output.memorySegment(), outputAddress, ByteOrder.LITTLE_ENDIAN);
            }
            if (upper < columns) {
                VectorMask<Float> mask = F32_SPECIES.indexInRange(upper, columns);
                long inputAddress = memoryOffset(input, row, upper);
                long outputAddress = memoryOffset(output, row, upper);
                FloatVector.fromMemorySegment(F32_SPECIES, input.memorySegment(), inputAddress,
                                ByteOrder.LITTLE_ENDIAN, mask)
                        .neg()
                        .intoMemorySegment(output.memorySegment(), outputAddress, ByteOrder.LITTLE_ENDIAN, mask);
            }
        }
    }

    private void negBf16(TensorRef input, TensorRef output) {
        int columns = input.shape().last();
        int upper = F32_BF16_SPECIES.loopBound(columns);
        for (int row = 0; row < input.shape().first(); row++) {
            for (int column = 0; column < upper; column += F32_BF16_SPECIES.length()) {
                storeBf16Vector(output, row, column, bf16Vector(input, row, column).neg());
            }
            for (int column = upper; column < columns; column++) {
                output.set(-input.get(row, column), row, column);
            }
        }
    }

    @Override
    public Either<OpSupport, Void> max(TensorRef input, int row, int offset, int length, TensorRef output) {
        if (!TensorLayouts.supportsCpuRowMajorKernel(input)
                || !TensorLayouts.supportsCpuRowMajorKernel(output)) {
            return Either.Left(OpSupport.Unsupported);
        }
        if (input.dType() != DType.F32) {
            return Either.Left(OpSupport.Unsupported);
        }
        Preconditions.checkArgument(input.dims() == 2, "max expects a 2D input");
        Preconditions.checkArgument(output.shape().first() == 1 && output.shape().last() == 1,
                "max output must have shape [1, 1]");
        Preconditions.checkArgument(output.dType() == DType.F32, "max output must be F32");
        Preconditions.checkArgument(row >= 0 && row < input.shape().first(), "max row out of bounds");
        Preconditions.checkArgument(offset >= 0 && length > 0 && offset + length <= input.shape().last(),
                "max window out of bounds");
        int i = offset;
        int upperBound = offset + F32_SPECIES.loopBound(length);
        FloatVector maximum = FloatVector.broadcast(F32_SPECIES, Float.NEGATIVE_INFINITY);
        for (; i < upperBound; i += F32_SPECIES.length()) {
            maximum = maximum.max(FloatVector.fromMemorySegment(F32_SPECIES, input.memorySegment(),
                    memoryOffset(input, row, i), ByteOrder.LITTLE_ENDIAN));
        }
        float result = maximum.reduceLanes(VectorOperators.MAX);
        for (; i < offset + length; i++) {
            result = Math.max(result, input.get(row, i));
        }
        output.set(result, 0, 0);
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> maxReduction(MaxReduction operation) {
        TensorRef input = operation.source();
        TensorRef values = operation.values();
        TensorRef indices = operation.indices();
        operation.validate();
        if (!supportsCpuContiguousReduction(input) || !supportsCpuContiguousReduction(values)
                || !supportsCpuContiguousReduction(indices)) {
            return Either.Left(OpSupport.Unsupported);
        }

        int columns = input.shape().last();
        int rows = Math.toIntExact(input.size() / columns);
        parallelReductionRows(rows, columns,
                row -> maxReductionRow(input, values, indices, row, columns));
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> subtract(Subtract operation) {
        operation.validate();
        TensorRef left = operation.left();
        TensorRef right = operation.right();
        TensorRef output = operation.output();
        if (!supportsCpuContiguousReduction(left) || !supportsCpuContiguousReduction(right)
                || !supportsCpuContiguousReduction(output)) {
            return Either.Left(OpSupport.Unsupported);
        }
        int columns = left.shape().last();
        int rows = Math.toIntExact(left.size() / columns);
        parallelReductionRows(rows, columns, row -> subtractRowMaximum(left, right, output, row, columns));
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> multiply(Multiply operation) {
        TensorRef left = operation.left();
        TensorRef right = operation.right();
        TensorRef output = operation.output();
        if (!supportsBroadcastBinary(left) || !supportsBroadcastBinary(right)
                || !supportsBroadcastBinary(output)) {
            return Either.Left(OpSupport.Unsupported);
        }

        if (operation.strategy() == BroadcastMultiplyStrategy.COORDINATE) {
            return multiplyCoordinate(operation);
        }

        int rank = output.dims();
        if (rank == 0) {
            output.set(left.get() * right.get());
            return Either.Right(null);
        }
        MultiplyPlan plan = multiplyPlan(left, right, output);
        if (plan.innerStrideLeft() != 0 && plan.innerStrideLeft() != 1
                || plan.innerStrideRight() != 0 && plan.innerStrideRight() != 1) {
            return Either.Left(OpSupport.Unsupported);
        }
        int parallelism = providerPool.getParallelism();
        if (plan.outer() > 1 && plan.elements() >= 32 * 1024 && parallelism > 1) {
            int tasksCount = Math.min(parallelism, plan.outer());
            ForkJoinTask<?>[] tasks = new ForkJoinTask<?>[tasksCount];
            for (int task = 0; task < tasksCount; task++) {
                int start = task * plan.outer() / tasksCount;
                int end = (task + 1) * plan.outer() / tasksCount;
                tasks[task] = providerPool.submit(() -> multiplyRange(left, right, output, plan, start, end));
            }
            for (ForkJoinTask<?> task : tasks) task.join();
        } else {
            multiplyRange(left, right, output, plan, 0, plan.outer());
        }
        return Either.Right(null);
    }

    /**
     * Reference-compatible traversal: computes broadcast coordinates for each
     * output row. The DIT tuner retains this path for shapes where offset
     * carry bookkeeping is slower.
     */
    private Either<OpSupport, Void> multiplyCoordinate(Multiply operation) {
        TensorRef left = operation.left();
        TensorRef right = operation.right();
        TensorRef output = operation.output();
        int rank = output.dims();
        if (rank == 0) {
            output.set(left.get() * right.get());
            return Either.Right(null);
        }
        MultiplyPlan plan = multiplyPlan(left, right, output);
        if (plan.innerStrideLeft() != 0 && plan.innerStrideLeft() != 1
                || plan.innerStrideRight() != 0 && plan.innerStrideRight() != 1) {
            return Either.Left(OpSupport.Unsupported);
        }
        int parallelism = providerPool.getParallelism();
        if (plan.outer() > 1 && plan.elements() >= 32 * 1024 && parallelism > 1) {
            int tasksCount = Math.min(parallelism, plan.outer());
            ForkJoinTask<?>[] tasks = new ForkJoinTask<?>[tasksCount];
            for (int task = 0; task < tasksCount; task++) {
                int start = task * plan.outer() / tasksCount;
                int end = (task + 1) * plan.outer() / tasksCount;
                tasks[task] = providerPool.submit(() -> multiplyRange(left, right, output, plan, start, end));
            }
            for (ForkJoinTask<?> task : tasks) task.join();
        } else {
            multiplyRange(left, right, output, plan, 0, plan.outer());
        }
        return Either.Right(null);
    }

    private void multiplyRange(TensorRef left, TensorRef right, TensorRef output, MultiplyPlan plan,
            int startOuter, int endOuter) {
        MemorySegment leftMemory = left.memorySegment();
        MemorySegment rightMemory = right.memorySegment();
        MemorySegment outputMemory = output.memorySegment();
        long leftBase = left.storageElementOffset(new int[left.dims()]);
        long rightBase = right.storageElementOffset(new int[right.dims()]);
        long outputBase = output.storageElementOffset(new int[output.dims()]);
        int[] counters = new int[Math.max(0, plan.sizes().length - 1)];
        long remaining = startOuter;
        for (int dimension = 0; dimension < counters.length; dimension++) {
            counters[dimension] = (int) (remaining % plan.sizes()[dimension + 1]);
            remaining /= plan.sizes()[dimension + 1];
            leftBase += (long) counters[dimension] * plan.leftStrides()[dimension + 1];
            rightBase += (long) counters[dimension] * plan.rightStrides()[dimension + 1];
            outputBase += (long) counters[dimension] * plan.outputStrides()[dimension + 1];
        }
        long[] bases = {leftBase, rightBase, outputBase};

        int inner = plan.sizes()[0];
        int width = F32_SPECIES.length();
        int doubleUpper = inner - inner % (2 * width);
        int upper = F32_SPECIES.loopBound(inner);
        for (int outer = startOuter; outer < endOuter; outer++) {
            long leftAddress = bases[0] * Float.BYTES;
            long rightAddress = bases[1] * Float.BYTES;
            long outputAddress = bases[2] * Float.BYTES;
            boolean leftScalar = plan.innerStrideLeft() == 0;
            boolean rightScalar = plan.innerStrideRight() == 0;
            int column = 0;
            for (; column < doubleUpper; column += 2 * width) {
                FloatVector left0 = loadMultiplyVector(leftMemory, leftAddress, column, leftScalar);
                FloatVector right0 = loadMultiplyVector(rightMemory, rightAddress, column, rightScalar);
                FloatVector left1 = loadMultiplyVector(leftMemory, leftAddress, column + width, leftScalar);
                FloatVector right1 = loadMultiplyVector(rightMemory, rightAddress, column + width, rightScalar);
                left0.mul(right0).intoMemorySegment(outputMemory,
                        outputAddress + (long) column * Float.BYTES, ByteOrder.LITTLE_ENDIAN);
                left1.mul(right1).intoMemorySegment(outputMemory,
                        outputAddress + (long) (column + width) * Float.BYTES, ByteOrder.LITTLE_ENDIAN);
            }
            for (; column < upper; column += width) {
                FloatVector leftValues = loadMultiplyVector(leftMemory, leftAddress, column, leftScalar);
                FloatVector rightValues = loadMultiplyVector(rightMemory, rightAddress, column, rightScalar);
                leftValues.mul(rightValues).intoMemorySegment(outputMemory,
                        outputAddress + (long) column * Float.BYTES, ByteOrder.LITTLE_ENDIAN);
            }
            if (upper < inner) {
                VectorMask<Float> mask = F32_SPECIES.indexInRange(upper, inner);
                FloatVector leftValues = loadMultiplyVector(leftMemory, leftAddress, upper, leftScalar, mask);
                FloatVector rightValues = loadMultiplyVector(rightMemory, rightAddress, upper, rightScalar, mask);
                leftValues.mul(rightValues).intoMemorySegment(outputMemory,
                        outputAddress + (long) upper * Float.BYTES, ByteOrder.LITTLE_ENDIAN, mask);
            }
            if (outer + 1 < endOuter) {
                for (int dimension = 0; dimension < counters.length; dimension++) {
                    counters[dimension]++;
                    if (counters[dimension] < plan.sizes()[dimension + 1]) {
                        bases[0] += plan.leftStrides()[dimension + 1];
                        bases[1] += plan.rightStrides()[dimension + 1];
                        bases[2] += plan.outputStrides()[dimension + 1];
                        break;
                    }
                    counters[dimension] = 0;
                    bases[0] -= (long) (plan.sizes()[dimension + 1] - 1)
                            * plan.leftStrides()[dimension + 1];
                    bases[1] -= (long) (plan.sizes()[dimension + 1] - 1)
                            * plan.rightStrides()[dimension + 1];
                    bases[2] -= (long) (plan.sizes()[dimension + 1] - 1)
                            * plan.outputStrides()[dimension + 1];
                }
            }
        }
    }

    private static FloatVector loadMultiplyVector(MemorySegment memory, long base, int column,
            boolean scalar) {
        return scalar
                ? FloatVector.broadcast(F32_SPECIES,
                memory.get(ValueLayout.JAVA_FLOAT_UNALIGNED, base))
                : FloatVector.fromMemorySegment(F32_SPECIES, memory,
                base + (long) column * Float.BYTES, ByteOrder.LITTLE_ENDIAN);
    }

    private static FloatVector loadMultiplyVector(MemorySegment memory, long base, int column,
            boolean scalar, VectorMask<Float> mask) {
        return scalar
                ? FloatVector.broadcast(F32_SPECIES,
                memory.get(ValueLayout.JAVA_FLOAT_UNALIGNED, base))
                : FloatVector.fromMemorySegment(F32_SPECIES, memory,
                base + (long) column * Float.BYTES, ByteOrder.LITTLE_ENDIAN, mask);
    }

    private static MultiplyPlan multiplyPlan(TensorRef left, TensorRef right, TensorRef output) {
        int rank = output.dims();
        int[] outputStrides = output.strides();
        int[] leftStrides = alignedBroadcastStrides(left, output);
        int[] rightStrides = alignedBroadcastStrides(right, output);
        Integer[] order = new Integer[rank];
        for (int dimension = 0; dimension < rank; dimension++) order[dimension] = dimension;
        java.util.Arrays.sort(order, java.util.Comparator.comparingInt(dimension -> outputStrides[dimension]));

        int[] sizes = new int[rank];
        int[] orderedLeft = new int[rank];
        int[] orderedRight = new int[rank];
        int[] orderedOutput = new int[rank];
        int count = 0;
        for (int index = 0; index < rank; index++) {
            int dimension = order[index];
            int size = output.shape().dim(dimension);
            if (count > 0 && canCoalesce(sizes[count - 1], size,
                    orderedLeft[count - 1], leftStrides[dimension],
                    orderedRight[count - 1], rightStrides[dimension],
                    orderedOutput[count - 1], outputStrides[dimension])) {
                sizes[count - 1] = Math.multiplyExact(sizes[count - 1], size);
            } else {
                sizes[count] = size;
                orderedLeft[count] = leftStrides[dimension];
                orderedRight[count] = rightStrides[dimension];
                orderedOutput[count] = outputStrides[dimension];
                count++;
            }
        }
        int[] finalSizes = java.util.Arrays.copyOf(sizes, count);
        int[] finalLeft = java.util.Arrays.copyOf(orderedLeft, count);
        int[] finalRight = java.util.Arrays.copyOf(orderedRight, count);
        int[] finalOutput = java.util.Arrays.copyOf(orderedOutput, count);
        int outer = 1;
        for (int dimension = 1; dimension < count; dimension++) {
            outer = Math.multiplyExact(outer, finalSizes[dimension]);
        }
        return new MultiplyPlan(finalSizes, finalLeft, finalRight, finalOutput,
                outer, Math.multiplyExact(outer, finalSizes[0]));
    }

    private static boolean canCoalesce(int innerSize, int outerSize,
            int innerLeft, int outerLeft, int innerRight, int outerRight,
            int innerOutput, int outerOutput) {
        return innerSize == 1 || outerSize == 1
                || (outerLeft == innerLeft * innerSize
                && outerRight == innerRight * innerSize
                && outerOutput == innerOutput * innerSize);
    }

    private static int[] alignedBroadcastStrides(TensorRef input, TensorRef output) {
        int rank = output.dims();
        int[] inputStrides = input.strides();
        int[] result = new int[rank];
        int offset = rank - input.dims();
        for (int dimension = 0; dimension < rank; dimension++) {
            if (dimension < offset) {
                result[dimension] = 0;
            } else {
                int inputDimension = dimension - offset;
                result[dimension] = input.shape().dim(inputDimension) == 1
                        && output.shape().dim(dimension) != 1
                        ? 0 : inputStrides[inputDimension];
            }
        }
        return result;
    }

    private record MultiplyPlan(int[] sizes, int[] leftStrides, int[] rightStrides,
            int[] outputStrides, int outer, long elements) {
        int innerStrideLeft() { return leftStrides[0]; }
        int innerStrideRight() { return rightStrides[0]; }
    }

    @Override
    public Either<OpSupport, Void> add(Add operation) {
        operation.validate();
        TensorRef left = operation.left();
        TensorRef right = operation.right();
        TensorRef output = operation.output();
        if (!supportsBroadcastBinary(left) || !supportsBroadcastBinary(right)
                || !supportsBroadcastBinary(output)) {
            return Either.Left(OpSupport.Unsupported);
        }
        int rank = output.dims();
        if (rank == 0) {
            output.set(left.get() + right.get());
            return Either.Right(null);
        }
        int columns = output.shape().last();
        int outer = Math.toIntExact(output.shape().size() / columns);
        int[] outputCoordinates = new int[rank];
        int[] leftCoordinates = new int[left.dims()];
        int[] rightCoordinates = new int[right.dims()];
        int[] leftStrides = broadcastStrides(left, output);
        int[] rightStrides = broadcastStrides(right, output);
        MemorySegment leftMemory = left.memorySegment();
        MemorySegment rightMemory = right.memorySegment();
        MemorySegment outputMemory = output.memorySegment();
        for (int outerIndex = 0; outerIndex < outer; outerIndex++) {
            outputCoordinates = TensorLayouts.coordinates(output.shape(), outerIndex * columns);
            int leftBase = broadcastBaseCoordinate(left, leftCoordinates, outputCoordinates, leftStrides);
            int rightBase = broadcastBaseCoordinate(right, rightCoordinates, outputCoordinates, rightStrides);
            long outputAddress = output.memorySegmentOffset(outerIndex * columns);
            long leftAddress = (long) leftBase * Float.BYTES;
            long rightAddress = (long) rightBase * Float.BYTES;
            multiplyRowF32(leftMemory, rightMemory, outputMemory, leftAddress, rightAddress,
                    outputAddress, columns, leftStrides[rank - 1] == 0, rightStrides[rank - 1] == 0);
        }
        return Either.Right(null);
    }

    private static int broadcastBaseCoordinate(TensorRef input, int[] inputCoordinates,
            int[] outputCoordinates, int[] broadcastStrides) {
        int offset = outputCoordinates.length - input.dims();
        for (int dimension = 0; dimension < input.dims(); dimension++) {
            int outputDimension = offset + dimension;
            inputCoordinates[dimension] = broadcastStrides[outputDimension] == 0
                    ? 0 : outputCoordinates[outputDimension];
        }
        return input.storageElementOffset(inputCoordinates);
    }

    private void multiplyRange(TensorRef left, TensorRef right, TensorRef output, MultiplyPlan plan,
            int startOuter, int endOuter) {
        MemorySegment leftMemory = left.memorySegment();
        MemorySegment rightMemory = right.memorySegment();
        MemorySegment outputMemory = output.memorySegment();
        long leftBase = left.storageElementOffset(new int[left.dims()]);
        long rightBase = right.storageElementOffset(new int[right.dims()]);
        long outputBase = output.storageElementOffset(new int[output.dims()]);
        int[] counters = new int[Math.max(0, plan.sizes().length - 1)];
        long remaining = startOuter;
        for (int dimension = 0; dimension < counters.length; dimension++) {
            counters[dimension] = (int) (remaining % plan.sizes()[dimension + 1]);
            remaining /= plan.sizes()[dimension + 1];
            leftBase += (long) counters[dimension] * plan.leftStrides()[dimension + 1];
            rightBase += (long) counters[dimension] * plan.rightStrides()[dimension + 1];
            outputBase += (long) counters[dimension] * plan.outputStrides()[dimension + 1];
        }
        long[] bases = {leftBase, rightBase, outputBase};

        int inner = plan.sizes()[0];
            for (int outer = startOuter; outer < endOuter; outer++) {
            long leftAddress = bases[0] * Float.BYTES;
            long rightAddress = bases[1] * Float.BYTES;
            long outputAddress = bases[2] * Float.BYTES;
            boolean leftScalar = plan.innerStrideLeft() == 0;
            boolean rightScalar = plan.innerStrideRight() == 0;
            multiplyRowF32(leftMemory, rightMemory, outputMemory, leftAddress, rightAddress,
                    outputAddress, inner, leftScalar, rightScalar);
            if (outer + 1 < endOuter) {
                for (int dimension = 0; dimension < counters.length; dimension++) {
                    counters[dimension]++;
                    if (counters[dimension] < plan.sizes()[dimension + 1]) {
                        bases[0] += plan.leftStrides()[dimension + 1];
                        bases[1] += plan.rightStrides()[dimension + 1];
                        bases[2] += plan.outputStrides()[dimension + 1];
                        break;
                    }
                    counters[dimension] = 0;
                    bases[0] -= (long) (plan.sizes()[dimension + 1] - 1)
                            * plan.leftStrides()[dimension + 1];
                    bases[1] -= (long) (plan.sizes()[dimension + 1] - 1)
                            * plan.rightStrides()[dimension + 1];
                    bases[2] -= (long) (plan.sizes()[dimension + 1] - 1)
                            * plan.outputStrides()[dimension + 1];
                }
            }
        }
    }

    /** Shared vector/tail kernel used by both broadcast traversal strategies. */
    private static void multiplyRowF32(MemorySegment leftMemory, MemorySegment rightMemory,
            MemorySegment outputMemory, long leftAddress, long rightAddress, long outputAddress,
            int columns, boolean leftScalar, boolean rightScalar) {
        int width = F32_SPECIES.length();
        int doubleUpper = columns - columns % (2 * width);
        int upper = F32_SPECIES.loopBound(columns);
        int column = 0;
        for (; column < doubleUpper; column += 2 * width) {
            loadMultiplyVector(leftMemory, leftAddress, column, leftScalar)
                    .mul(loadMultiplyVector(rightMemory, rightAddress, column, rightScalar))
                    .intoMemorySegment(outputMemory, outputAddress + (long) column * Float.BYTES,
                            ByteOrder.LITTLE_ENDIAN);
            loadMultiplyVector(leftMemory, leftAddress, column + width, leftScalar)
                    .mul(loadMultiplyVector(rightMemory, rightAddress, column + width, rightScalar))
                    .intoMemorySegment(outputMemory, outputAddress + (long) (column + width) * Float.BYTES,
                            ByteOrder.LITTLE_ENDIAN);
        }
        for (; column < upper; column += width) {
            loadMultiplyVector(leftMemory, leftAddress, column, leftScalar)
                    .mul(loadMultiplyVector(rightMemory, rightAddress, column, rightScalar))
                    .intoMemorySegment(outputMemory, outputAddress + (long) column * Float.BYTES,
                            ByteOrder.LITTLE_ENDIAN);
        }
        if (upper < columns) {
            VectorMask<Float> mask = F32_SPECIES.indexInRange(upper, columns);
            loadMultiplyVector(leftMemory, leftAddress, upper, leftScalar, mask)
                    .mul(loadMultiplyVector(rightMemory, rightAddress, upper, rightScalar, mask))
                    .intoMemorySegment(outputMemory, outputAddress + (long) upper * Float.BYTES,
                            ByteOrder.LITTLE_ENDIAN, mask);
        }
    }

    private static FloatVector loadMultiplyVector(MemorySegment memory, long base, int column,
            boolean scalar) {
        return scalar
                ? FloatVector.broadcast(F32_SPECIES,
                memory.get(ValueLayout.JAVA_FLOAT_UNALIGNED, base))
                : FloatVector.fromMemorySegment(F32_SPECIES, memory,
                base + (long) column * Float.BYTES, ByteOrder.LITTLE_ENDIAN);
    }

    private static FloatVector loadMultiplyVector(MemorySegment memory, long base, int column,
            boolean scalar, VectorMask<Float> mask) {
        return scalar
                ? FloatVector.broadcast(F32_SPECIES,
                memory.get(ValueLayout.JAVA_FLOAT_UNALIGNED, base))
                : FloatVector.fromMemorySegment(F32_SPECIES, memory,
                base + (long) column * Float.BYTES, ByteOrder.LITTLE_ENDIAN, mask);
    }

    private static MultiplyPlan multiplyPlan(TensorRef left, TensorRef right, TensorRef output) {
        int rank = output.dims();
        int[] outputStrides = output.strides();
        int[] leftStrides = alignedBroadcastStrides(left, output);
        int[] rightStrides = alignedBroadcastStrides(right, output);
        Integer[] order = new Integer[rank];
        for (int dimension = 0; dimension < rank; dimension++) order[dimension] = dimension;
        java.util.Arrays.sort(order, java.util.Comparator.comparingInt(dimension -> outputStrides[dimension]));

        int[] sizes = new int[rank];
        int[] orderedLeft = new int[rank];
        int[] orderedRight = new int[rank];
        int[] orderedOutput = new int[rank];
        int count = 0;
        for (int index = 0; index < rank; index++) {
            int dimension = order[index];
            int size = output.shape().dim(dimension);
            if (count > 0 && canCoalesce(sizes[count - 1], size,
                    orderedLeft[count - 1], leftStrides[dimension],
                    orderedRight[count - 1], rightStrides[dimension],
                    orderedOutput[count - 1], outputStrides[dimension])) {
                sizes[count - 1] = Math.multiplyExact(sizes[count - 1], size);
            } else {
                sizes[count] = size;
                orderedLeft[count] = leftStrides[dimension];
                orderedRight[count] = rightStrides[dimension];
                orderedOutput[count] = outputStrides[dimension];
                count++;
            }
        }
        int[] finalSizes = java.util.Arrays.copyOf(sizes, count);
        int[] finalLeft = java.util.Arrays.copyOf(orderedLeft, count);
        int[] finalRight = java.util.Arrays.copyOf(orderedRight, count);
        int[] finalOutput = java.util.Arrays.copyOf(orderedOutput, count);
        int outer = 1;
        for (int dimension = 1; dimension < count; dimension++) {
            outer = Math.multiplyExact(outer, finalSizes[dimension]);
        }
        return new MultiplyPlan(finalSizes, finalLeft, finalRight, finalOutput,
                outer, Math.multiplyExact(outer, finalSizes[0]));
    }

    private static boolean canCoalesce(int innerSize, int outerSize,
            int innerLeft, int outerLeft, int innerRight, int outerRight,
            int innerOutput, int outerOutput) {
        return innerSize == 1 || outerSize == 1
                || (outerLeft == innerLeft * innerSize
                && outerRight == innerRight * innerSize
                && outerOutput == innerOutput * innerSize);
    }

    private static int[] alignedBroadcastStrides(TensorRef input, TensorRef output) {
        int rank = output.dims();
        int[] inputStrides = input.strides();
        int[] result = new int[rank];
        int offset = rank - input.dims();
        for (int dimension = 0; dimension < rank; dimension++) {
            if (dimension < offset) {
                result[dimension] = 0;
            } else {
                int inputDimension = dimension - offset;
                result[dimension] = input.shape().dim(inputDimension) == 1
                        && output.shape().dim(dimension) != 1
                        ? 0 : inputStrides[inputDimension];
            }
        }
        return result;
    }

    private record MultiplyPlan(int[] sizes, int[] leftStrides, int[] rightStrides,
            int[] outputStrides, int outer, long elements) {
        int innerStrideLeft() { return leftStrides[0]; }
        int innerStrideRight() { return rightStrides[0]; }
    }

    @Override
    public Either<OpSupport, Void> add(Add operation) {
        operation.validate();
        TensorRef left = operation.left();
        TensorRef right = operation.right();
        TensorRef output = operation.output();
        if (!supportsBroadcastBinary(left) || !supportsBroadcastBinary(right)
                || !supportsBroadcastBinary(output)) {
            return Either.Left(OpSupport.Unsupported);
        }
        int rank = output.dims();
        if (rank == 0) {
            output.set(left.get() + right.get());
            return Either.Right(null);
        }
        int columns = output.shape().last();
        int outer = Math.toIntExact(output.shape().size() / columns);
        int[] leftStrides = broadcastStrides(left, output);
        int[] rightStrides = broadcastStrides(right, output);
        if ((leftStrides[rank - 1] != 0 && leftStrides[rank - 1] != 1)
                || (rightStrides[rank - 1] != 0 && rightStrides[rank - 1] != 1)) {
            return Either.Left(OpSupport.Unsupported);
        }
        MemorySegment leftMemory = left.memorySegment();
        MemorySegment rightMemory = right.memorySegment();
        MemorySegment outputMemory = output.memorySegment();
        int upper = F32_SPECIES.loopBound(columns);
        boolean leftScalar = leftStrides[rank - 1] == 0;
        boolean rightScalar = rightStrides[rank - 1] == 0;
        // Start at each view's origin. Only the outer dimensions advance between SIMD rows.
        int[] row = new int[rank - 1];
        long leftBase = left.storageElementOffset(new int[left.dims()]);
        long rightBase = right.storageElementOffset(new int[right.dims()]);
        for (int outerIndex = 0; outerIndex < outer; outerIndex++) {
            long outputAddress = output.memorySegmentOffset(outerIndex * columns);
            long leftAddress = leftBase * Float.BYTES;
            long rightAddress = rightBase * Float.BYTES;
            for (int column = 0; column < upper; column += F32_SPECIES.length()) {
                FloatVector leftValues = leftScalar
                        ? FloatVector.broadcast(F32_SPECIES,
                        leftMemory.get(ValueLayout.JAVA_FLOAT_UNALIGNED, leftAddress))
                        : FloatVector.fromMemorySegment(F32_SPECIES, leftMemory,
                        leftAddress + (long) column * Float.BYTES, ByteOrder.LITTLE_ENDIAN);
                FloatVector rightValues = rightScalar
                        ? FloatVector.broadcast(F32_SPECIES,
                        rightMemory.get(ValueLayout.JAVA_FLOAT_UNALIGNED, rightAddress))
                        : FloatVector.fromMemorySegment(F32_SPECIES, rightMemory,
                        rightAddress + (long) column * Float.BYTES, ByteOrder.LITTLE_ENDIAN);
                leftValues.add(rightValues).intoMemorySegment(outputMemory,
                        outputAddress + (long) column * Float.BYTES, ByteOrder.LITTLE_ENDIAN);
            }
            if (upper < columns) {
                VectorMask<Float> mask = F32_SPECIES.indexInRange(upper, columns);
                FloatVector leftValues = leftScalar
                        ? FloatVector.broadcast(F32_SPECIES,
                        leftMemory.get(ValueLayout.JAVA_FLOAT_UNALIGNED, leftAddress))
                        : FloatVector.fromMemorySegment(F32_SPECIES, leftMemory,
                        leftAddress + (long) upper * Float.BYTES, ByteOrder.LITTLE_ENDIAN, mask);
                FloatVector rightValues = rightScalar
                        ? FloatVector.broadcast(F32_SPECIES,
                        rightMemory.get(ValueLayout.JAVA_FLOAT_UNALIGNED, rightAddress))
                        : FloatVector.fromMemorySegment(F32_SPECIES, rightMemory,
                        rightAddress + (long) upper * Float.BYTES, ByteOrder.LITTLE_ENDIAN, mask);
                leftValues.add(rightValues).intoMemorySegment(outputMemory,
                        outputAddress + (long) upper * Float.BYTES, ByteOrder.LITTLE_ENDIAN, mask);
            }
            // A broadcast axis has stride zero. On wrap, rewind its contribution and carry.
            for (int axis = row.length - 1; axis >= 0; axis--) {
                if (++row[axis] < output.shape().dim(axis)) {
                    leftBase += leftStrides[axis];
                    rightBase += rightStrides[axis];
                    break;
                }
                leftBase -= (long) (row[axis] - 1) * leftStrides[axis];
                rightBase -= (long) (row[axis] - 1) * rightStrides[axis];
                row[axis] = 0;
            }
        }
        return Either.Right(null);
    }

    private static boolean supportsBroadcastBinary(TensorRef tensor) {
        return "cpu".equals(tensor.device()) && tensor.dType() == DType.F32
                && !tensor.shape().isSparse() && tensor.isContiguous();
    }

    private static int[] broadcastStrides(TensorRef input, TensorRef output) {
        int rank = output.dims();
        int[] inputStrides = input.strides();
        int[] result = new int[rank];
        int offset = rank - input.dims();
        for (int dimension = 0; dimension < rank; dimension++) {
            if (dimension < offset) {
                result[dimension] = 0;
            } else {
                int inputDimension = dimension - offset;
                result[dimension] = input.shape().dim(inputDimension) == 1
                        && output.shape().dim(dimension) != 1 ? 0 : inputStrides[inputDimension];
            }
        }
        return result;
    }

    @Override
    public Either<OpSupport, Void> softmax(Softmax operation) {
        operation.validate();
        TensorRef input = operation.source();
        TensorRef output = operation.output();
        if (!supportsCpuContiguousReduction(input) || !supportsCpuContiguousReduction(output)
                || output.dType() != DType.F32) {
            return Either.Left(OpSupport.Unsupported);
        }
        int columns = input.shape().last();
        int rows = Math.toIntExact(input.size() / columns);
        parallelReductionRows(rows, columns, row -> softmaxRowF32(input, output, row, columns));
        return Either.Right(null);
    }

    private void parallelReductionRows(int rows, int columns, java.util.function.IntConsumer action) {
        int rowsPerTask = Math.max(1, MAX_REDUCTION_TASK_ELEMENTS / columns);
        if (rows <= rowsPerTask || providerPool.getParallelism() <= 1) {
            for (int row = 0; row < rows; row++) action.accept(row);
            return;
        }
        int taskCount = (rows + rowsPerTask - 1) / rowsPerTask;
        ForkJoinTask<?>[] tasks = new ForkJoinTask<?>[taskCount];
        for (int task = 0; task < taskCount; task++) {
            int startRow = task * rowsPerTask;
            int endRow = Math.min(rows, startRow + rowsPerTask);
            tasks[task] = providerPool.submit(() -> {
                for (int row = startRow; row < endRow; row++) action.accept(row);
            });
        }
        for (ForkJoinTask<?> task : tasks) task.join();
    }

    private static boolean supportsCpuContiguousReduction(TensorRef tensor) {
        return "cpu".equals(tensor.device()) && !tensor.shape().isSparse() && tensor.isContiguous()
                && (tensor.dType() == DType.F32 || tensor.dType() == DType.BF16 || tensor.dType() == DType.F16);
    }

    private void maxReductionRow(TensorRef input, TensorRef valuesOutput, TensorRef indicesOutput,
            int row, int columns) {
        DType dtype = input.dType();
        VectorSpecies<Float> species = dtype == DType.F32 ? F32_SPECIES : F32_BF16_SPECIES;
        long inputAddress = input.memorySegmentOffset(row * columns);
        FloatVector negativeInfinity = FloatVector.broadcast(species, Float.NEGATIVE_INFINITY);
        float maximum = Float.NEGATIVE_INFINITY;
        int maximumIndex = 0;
        int firstNan = -1;
        int upper = species.loopBound(columns);
        for (int column = 0; column < upper; column += species.length()) {
            long address = inputAddress + (long) column * dtype.size();
            FloatVector values = reductionVector(input, dtype, species, address);
            VectorMask<Float> nanMask = values.test(VectorOperators.IS_NAN);
            if (firstNan < 0 && nanMask.anyTrue()) firstNan = column + nanMask.firstTrue();
            FloatVector finiteValues = values.blend(negativeInfinity, nanMask);
            float chunkMaximum = finiteValues.reduceLanes(VectorOperators.MAX);
            if (chunkMaximum > maximum) {
                int localMaximumIndex = values.eq(chunkMaximum).firstTrue();
                maximumIndex = column + localMaximumIndex;
                maximum = input.get(TensorLayouts.coordinates(input.shape(), row * columns + maximumIndex));
            }
        }

        for (int column = upper; column < columns; column++) {
            int[] coordinates = TensorLayouts.coordinates(input.shape(), row * columns + column);
            float value = input.get(coordinates);
            if (Float.isNaN(value)) {
                if (firstNan < 0) firstNan = column;
            } else if (value > maximum) {
                maximum = value;
                maximumIndex = column;
            }
        }

        if (firstNan >= 0) {
            maximum = input.get(TensorLayouts.coordinates(input.shape(), row * columns + firstNan));
            maximumIndex = firstNan;
        }
        int[] outputCoordinates = TensorLayouts.coordinates(valuesOutput.shape(), row);
        valuesOutput.set(maximum, outputCoordinates);
        indicesOutput.set(maximumIndex, TensorLayouts.coordinates(indicesOutput.shape(), row));
    }

    private void subtractRowMaximum(TensorRef left, TensorRef right, TensorRef output, int row, int columns) {
        DType dtype = left.dType();
        VectorSpecies<Float> species = dtype == DType.F32 ? F32_SPECIES : F32_BF16_SPECIES;
        int[] rightCoordinates = TensorLayouts.coordinates(right.shape(), row);
        float rowMaximum = right.get(rightCoordinates);
        FloatVector maximum = FloatVector.broadcast(species, rowMaximum);
        long leftAddress = left.memorySegmentOffset(row * columns);
        long outputAddress = output.memorySegmentOffset(row * columns);
        int upper = species.loopBound(columns);
        for (int column = 0; column < upper; column += species.length()) {
            long sourceAddress = leftAddress + (long) column * dtype.size();
            long targetAddress = outputAddress + (long) column * dtype.size();
            FloatVector result = reductionVector(left, dtype, species, sourceAddress).sub(maximum);
            storeReductionVector(output, dtype, targetAddress, result);
        }
        int[] leftCoordinates = TensorLayouts.coordinates(left.shape(), row * columns);
        int[] outputCoordinates = TensorLayouts.coordinates(output.shape(), row * columns);
        for (int column = upper; column < columns; column++) {
            leftCoordinates[leftCoordinates.length - 1] = column;
            outputCoordinates[outputCoordinates.length - 1] = column;
            output.set(left.get(leftCoordinates) - rowMaximum, outputCoordinates);
        }
    }

    private void softmaxRowF32(TensorRef input, TensorRef output, int row, int columns) {
        DType inputType = input.dType();
        VectorSpecies<Float> species = inputType == DType.F32 ? F32_SPECIES : F32_BF16_SPECIES;
        long inputAddress = input.memorySegmentOffset(row * columns);
        long outputAddress = output.memorySegmentOffset(row * columns);
        FloatVector negativeInfinity = FloatVector.broadcast(species, Float.NEGATIVE_INFINITY);
        FloatVector maxVector = negativeInfinity;
        int upper = species.loopBound(columns);
        boolean hasNaN = false;
        for (int column = 0; column < upper; column += species.length()) {
            long address = inputAddress + (long) column * inputType.size();
            FloatVector values = reductionVector(input, inputType, species, address);
            VectorMask<Float> nanMask = values.test(VectorOperators.IS_NAN);
            hasNaN |= nanMask.anyTrue();
            maxVector = maxVector.max(values.blend(negativeInfinity, nanMask));
        }
        float maximum = maxVector.reduceLanes(VectorOperators.MAX);
        int[] inputCoordinates = TensorLayouts.coordinates(input.shape(), row * columns);
        for (int column = upper; column < columns; column++) {
            inputCoordinates[inputCoordinates.length - 1] = column;
            float value = input.get(inputCoordinates);
            if (Float.isNaN(value)) {
                hasNaN = true;
            } else if (value > maximum) {
                maximum = value;
            }
        }
        if (hasNaN) {
            fillNaNRow(output, row, columns, species, outputAddress);
            return;
        }

        FloatVector sumVector = FloatVector.zero(species);
        int column = 0;
        for (; column < upper; column += species.length()) {
            long inputColumnAddress = inputAddress + (long) column * inputType.size();
            long outputColumnAddress = outputAddress + (long) column * Float.BYTES;
            FloatVector shifted = reductionVector(input, inputType, species, inputColumnAddress)
                    .sub(FloatVector.broadcast(species, maximum));
            FloatVector exponential = shifted.lanewise(VectorOperators.EXP);
            exponential.intoMemorySegment(output.memorySegment(), outputColumnAddress, ByteOrder.LITTLE_ENDIAN);
            sumVector = sumVector.add(exponential);
        }
        float sum = sumVector.reduceLanes(VectorOperators.ADD);
        for (; column < columns; column++) {
            int[] coordinates = TensorLayouts.coordinates(input.shape(), row * columns + column);
            float exponential = (float) FastMath.exp(input.get(coordinates) - maximum);
            output.set(exponential, coordinates);
            sum += exponential;
        }

        FloatVector divisor = FloatVector.broadcast(species, sum);
        for (column = 0; column < upper; column += species.length()) {
            long address = outputAddress + (long) column * Float.BYTES;
            FloatVector.fromMemorySegment(species, output.memorySegment(), address, ByteOrder.LITTLE_ENDIAN)
                    .div(divisor)
                    .intoMemorySegment(output.memorySegment(), address, ByteOrder.LITTLE_ENDIAN);
        }
        for (; column < columns; column++) {
            float value = output.get(TensorLayouts.coordinates(output.shape(), row * columns + column));
            output.set(value / sum, TensorLayouts.coordinates(output.shape(), row * columns + column));
        }
    }

    private static void fillNaNRow(TensorRef output, int row, int columns, VectorSpecies<Float> species,
            long outputAddress) {
        FloatVector nan = FloatVector.broadcast(species, Float.NaN);
        int upper = species.loopBound(columns);
        for (int column = 0; column < upper; column += species.length()) {
            nan.intoMemorySegment(output.memorySegment(), outputAddress + (long) column * Float.BYTES,
                    ByteOrder.LITTLE_ENDIAN);
        }
        for (int column = upper; column < columns; column++) {
            output.set(Float.NaN, TensorLayouts.coordinates(output.shape(), row * columns + column));
        }
    }

    private void storeReductionVector(TensorRef output, DType dtype, long address, FloatVector values) {
        if (dtype == DType.F32) {
            values.intoMemorySegment(output.memorySegment(), address, ByteOrder.LITTLE_ENDIAN);
        } else if (dtype == DType.BF16) {
            storeBf16Vector(output, address, values);
        } else {
            floatBitsToF16(values.reinterpretAsInts())
                    .intoMemorySegment(output.memorySegment(), address, ByteOrder.LITTLE_ENDIAN);
        }
    }

    private FloatVector reductionVector(TensorRef input, DType dtype, VectorSpecies<Float> species,
            long address) {
        if (dtype == DType.F32) {
            return FloatVector.fromMemorySegment(species, input.memorySegment(), address, ByteOrder.LITTLE_ENDIAN);
        }
        if (dtype == DType.BF16) {
            return bf16Vector(input, address);
        }
        ShortVector half = ShortVector.fromMemorySegment(BF16_SPECIES, input.memorySegment(), address,
                ByteOrder.LITTLE_ENDIAN);
        return f16ToFloatBits(half).reinterpretAsFloats();
    }

    private static FloatVector bf16Vector(TensorRef tensor, long address) {
        return ShortVector.fromMemorySegment(BF16_SPECIES, tensor.memorySegment(), address, ByteOrder.LITTLE_ENDIAN)
                .convertShape(VectorOperators.S2I, IntVector.SPECIES_256, 0)
                .lanewise(VectorOperators.AND, IntVector.broadcast(IntVector.SPECIES_256, 0xffff))
                .lanewise(VectorOperators.LSHL, BF16_BYTE_SHIFT_256)
                .reinterpretAsFloats();
    }

    @Override
    public Either<OpSupport, Void> argMax(TensorRef input, TensorRef output, int offset, int length) {
        if (!TensorLayouts.supportsCpuRowMajorKernel(input)
                || !TensorLayouts.supportsCpuRowMajorKernel(output)) {
            return Either.Left(OpSupport.Unsupported);
        }
        if (input.dType() != DType.F32) {
            return Either.Left(OpSupport.Unsupported);
        }
        Preconditions.checkArgument(input.shape().first() == 1, "argMax expects one row");
        Preconditions.checkArgument(output.shape().first() == 1 && output.shape().last() == 2,
                "argMax output must have shape [1, 2]");
        Preconditions.checkArgument(output.dType() == DType.F32, "argMax output must be F32");
        Preconditions.checkArgument(offset >= 0 && length > 0 && offset + length <= input.shape().last(),
                "argMax window out of bounds");
        int i = offset;
        int upperBound = offset + F32_SPECIES.loopBound(length);
        FloatVector maxVector = FloatVector.broadcast(F32_SPECIES, Float.NEGATIVE_INFINITY);
        for (; i < upperBound; i += F32_SPECIES.length()) {
            maxVector = maxVector.max(FloatVector.fromMemorySegment(F32_SPECIES, input.memorySegment(),
                    memoryOffset(input, 0, i), ByteOrder.LITTLE_ENDIAN));
        }
        float maxValue = maxVector.reduceLanes(VectorOperators.MAX);
        for (; i < offset + length; i++) {
            maxValue = Math.max(maxValue, input.get(0, i));
        }
        int maxIndex = offset;
        for (i = offset; i < offset + length; i++) {
            if (input.get(0, i) == maxValue) {
                maxIndex = i;
                break;
            }
        }
        output.set(maxIndex, 0, 0);
        output.set(maxValue, 0, 1);
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> accumulate(TensorRef a, TensorRef b, int offset, int length) {
        if (!TensorLayouts.supportsCpuRowMajorKernel(a)
                || !TensorLayouts.supportsCpuRowMajorKernel(b)) {
            return Either.Left(OpSupport.Unsupported);
        }
        boolean supported = a.dType() == DType.F32
                ? b.dType() == DType.F32 || b.dType() == DType.Q4 || b.dType() == DType.BF16
                : a.dType() == DType.BF16 && b.dType() == DType.BF16;
        if (!supported) {
            return Either.Left(OpSupport.Unsupported);
        }
        Preconditions.checkArgument(a.dims() == b.dims());
        Preconditions.checkArgument(a.shape().last() == b.shape().last());
        Preconditions.checkArgument(b.shape().first() == 1 || a.shape().first() == b.shape().first());
        Preconditions.checkArgument(offset >= 0 && length >= 0 && offset + length <= a.shape().last());
        boolean broadcast = b.shape().first() == 1;
        for (int row = 0; row < a.shape().first(); row++) {
            int sourceRow = broadcast ? 0 : row;
            if (a.dType() == DType.F32 && b.dType() == DType.F32) {
                accumulateF32(a, b, row, sourceRow, offset, length);
            } else if (a.dType() == DType.F32 && b.dType() == DType.BF16) {
                accumulateF32Bf16(a, b, row, sourceRow, offset, length);
            } else if (a.dType() == DType.BF16 && b.dType() == DType.BF16) {
                accumulateBf16(a, b, row, sourceRow, offset, length);
            } else {
                accumulateF32Q4(a, b, row, sourceRow, offset, length);
            }
        }
        return Either.Right(null);
    }

    private void accumulateF32(TensorRef target, TensorRef source, int targetRow, int sourceRow,
            int offset, int length) {
        int i = offset;
        int end = offset + length;
        int upperBound = offset + F32_SPECIES.loopBound(length);
        for (; i < upperBound; i += F32_SPECIES.length()) {
            FloatVector a = FloatVector.fromMemorySegment(F32_SPECIES, target.memorySegment(),
                    memoryOffset(target, targetRow, i), ByteOrder.LITTLE_ENDIAN);
            FloatVector b = FloatVector.fromMemorySegment(F32_SPECIES, source.memorySegment(),
                    memoryOffset(source, sourceRow, i), ByteOrder.LITTLE_ENDIAN);
            a.add(b).intoMemorySegment(target.memorySegment(), memoryOffset(target, targetRow, i),
                    ByteOrder.LITTLE_ENDIAN);
        }
        for (; i < end; i++) {
            target.set(target.get(targetRow, i) + source.get(sourceRow, i), targetRow, i);
        }
    }

    private void accumulateF32Bf16(TensorRef target, TensorRef source, int targetRow, int sourceRow,
            int offset, int length) {
        int i = offset;
        int end = offset + length;
        int upperBound = offset + F32_BF16_SPECIES.loopBound(length);
        for (; i < upperBound; i += F32_BF16_SPECIES.length()) {
            FloatVector a = FloatVector.fromMemorySegment(F32_BF16_SPECIES, target.memorySegment(),
                    memoryOffset(target, targetRow, i), ByteOrder.LITTLE_ENDIAN);
            a.add(bf16Vector(source, sourceRow, i)).intoMemorySegment(target.memorySegment(),
                    memoryOffset(target, targetRow, i), ByteOrder.LITTLE_ENDIAN);
        }
        for (; i < end; i++) {
            target.set(target.get(targetRow, i) + source.get(sourceRow, i), targetRow, i);
        }
    }

    private void accumulateBf16(TensorRef target, TensorRef source, int targetRow, int sourceRow,
            int offset, int length) {
        int i = offset;
        int end = offset + length;
        int upperBound = offset + F32_BF16_SPECIES.loopBound(length);
        for (; i < upperBound; i += F32_BF16_SPECIES.length()) {
            FloatVector sum = bf16Vector(target, targetRow, i).add(bf16Vector(source, sourceRow, i));
            IntVector rounded = roundFloatBitsToBf16(sum.reinterpretAsInts());
            ShortVector result = (ShortVector) rounded.lanewise(VectorOperators.LSHR, 16)
                    .convertShape(VectorOperators.I2S, BF16_SPECIES, 0);
            result.intoMemorySegment(target.memorySegment(), memoryOffset(target, targetRow, i),
                    ByteOrder.LITTLE_ENDIAN);
        }
        for (; i < end; i++) {
            target.set(target.get(targetRow, i) + source.get(sourceRow, i), targetRow, i);
        }
    }

    private void accumulateF32Q4(TensorRef target, TensorRef source, int targetRow, int sourceRow,
            int offset, int length) {
        int end = offset + length;
        for (int column = offset; column < end; column += Q4Layout.BLOCK_SIZE) {
            int blockLength = Math.min(Q4Layout.BLOCK_SIZE, end - column);
            if (blockLength != Q4Layout.BLOCK_SIZE) {
                for (int i = column; i < end; i++) {
                    target.set(target.get(targetRow, i) + source.get(sourceRow, i), targetRow, i);
                }
                return;
            }
            float scale = Q4Layout.scale(source).get(sourceRow, Q4Layout.blockIndex(column));
            ByteVector packed = ByteVector.fromMemorySegment(ByteVector.SPECIES_128, source.memorySegment(),
                    memoryOffset(source, sourceRow, column), ByteOrder.LITTLE_ENDIAN);
            FloatVector low = (FloatVector) packed.lanewise(VectorOperators.AND, Q4_MASK)
                    .sub(Q4_ZERO).convertShape(VectorOperators.B2F, FloatVector.SPECIES_512, 0);
            FloatVector high = (FloatVector) packed.lanewise(VectorOperators.ASHR, Q4_SHIFT)
                    .lanewise(VectorOperators.AND, Q4_MASK).sub(Q4_ZERO)
                    .convertShape(VectorOperators.B2F, FloatVector.SPECIES_512, 0);
            FloatVector lowTarget = FloatVector.fromMemorySegment(FloatVector.SPECIES_512, target.memorySegment(),
                    memoryOffset(target, targetRow, column), ByteOrder.LITTLE_ENDIAN);
            FloatVector highTarget = FloatVector.fromMemorySegment(FloatVector.SPECIES_512, target.memorySegment(),
                    memoryOffset(target, targetRow, column + Q4Layout.HALF_BLOCK), ByteOrder.LITTLE_ENDIAN);
            lowTarget.add(low.mul(scale)).intoMemorySegment(target.memorySegment(),
                    memoryOffset(target, targetRow, column), ByteOrder.LITTLE_ENDIAN);
            highTarget.add(high.mul(scale)).intoMemorySegment(target.memorySegment(),
                    memoryOffset(target, targetRow, column + Q4Layout.HALF_BLOCK), ByteOrder.LITTLE_ENDIAN);
        }
    }
    private static final VectorSpecies<Float> F32_SPECIES = FloatVector.SPECIES_PREFERRED;
    private static final VectorSpecies<Float> F32_BF16_SPECIES = FloatVector.SPECIES_256;
    private static final VectorSpecies<Integer> F16_INT_SPECIES = IntVector.SPECIES_256;
    private static final VectorSpecies<Short> BF16_SPECIES = ShortVector.SPECIES_128;
    private static final VectorSpecies<Byte> Q8_BYTE_SPECIES = ByteVector.SPECIES_128;
    private static final VectorSpecies<Float> Q8_FLOAT_SPECIES = FloatVector.SPECIES_512;
    private static final ByteVector Q4_MASK = ByteVector.broadcast(ByteVector.SPECIES_128, (byte) 0x0f);
    private static final ByteVector Q4_ZERO = ByteVector.broadcast(ByteVector.SPECIES_128, (byte) 8);
    private static final ByteVector Q4_SHIFT = ByteVector.broadcast(ByteVector.SPECIES_128, (byte) 4);
    private static final IntVector BF16_BYTE_SHIFT_256 = IntVector.broadcast(IntVector.SPECIES_256, 16);
    private static final IntVector BF16_ROUND_BIAS = IntVector.broadcast(IntVector.SPECIES_256, 0x7fff);
    private static final IntVector BF16_ROUND_LSB_MASK = IntVector.broadcast(IntVector.SPECIES_256, 1);

    @Override
    public Either<OpSupport, Void> reshape(TensorRef input, TensorRef output) {
        return reshape(input, output, Threading.NONE);
    }

    @Override
    public Either<OpSupport, Void> reshape(TensorRef input, TensorRef output, Threading threading) {
        Preconditions.checkArgument(input.dims() == 2 && output.dims() == 2, "Reshape requires 2D tensors");
        Preconditions.checkArgument(input.shape().equals(output.shape()), "Input and output shapes must match");
        if (!TensorLayouts.supportsCpuRowMajorKernel(input)
                || !TensorLayouts.supportsCpuRowMajorKernel(output)) {
            return Either.Left(OpSupport.Unsupported);
        }
        if (input.dType() == output.dType()) {
            copySameDType(input, output);
            return Either.Right(null);
        }
        if (input.dType() == DType.F32 && output.dType() == DType.BF16) {
            if (threading == Threading.PROVIDER) {
                parallelRows(input, row -> reshapeF32ToBF16Row(input, output, row));
            } else {
                reshapeF32ToBF16(input, output);
            }
            return Either.Right(null);
        }
        if (input.dType() == DType.BF16 && output.dType() == DType.F32) {
            if (threading == Threading.PROVIDER) {
                parallelRows(input, row -> reshapeBF16ToF32Row(input, output, row));
            } else {
                reshapeBF16ToF32(input, output);
            }
            return Either.Right(null);
        }
        if (input.dType() == DType.F16 && output.dType() == DType.F32) {
            reshapeF16ToF32(input, output);
            return Either.Right(null);
        }
        if (input.dType() == DType.F16 && output.dType() == DType.BF16) {
            reshapeF16ToBF16(input, output);
            return Either.Right(null);
        }
        if (input.dType() == DType.F32 && output.dType() == DType.F16) {
            reshapeF32ToF16(input, output);
            return Either.Right(null);
        }
        if (input.dType() == DType.BF16 && output.dType() == DType.F16) {
            reshapeBF16ToF16(input, output);
            return Either.Right(null);
        }
        if (input.dType() == DType.F16) {
            return Either.Left(OpSupport.Unsupported);
        }
        if (output.dType() == DType.I8) {
            reshapeToI8(input, output);
            return Either.Right(null);
        }
        if (output.dType() == DType.Q4) {
            reshapeToQ4(input, output);
            return Either.Right(null);
        }
        if ((input.dType() == DType.I8 || input.dType() == DType.Q4)
                && (output.dType() == DType.F32 || output.dType() == DType.BF16)) {
            reshapeQuantizedToDense(input, output);
            return Either.Right(null);
        }
        return Either.Left(OpSupport.Unsupported);
    }

    private void parallelRows(TensorRef input, java.util.function.IntConsumer action) {
        int rows = (int) input.shape().first();
        ForkJoinTask<?>[] tasks = new ForkJoinTask<?>[rows];
        for (int row = 0; row < rows; row++) {
            int currentRow = row;
            tasks[row] = providerPool.submit(() -> action.accept(currentRow));
        }
        for (ForkJoinTask<?> task : tasks) task.join();
    }

    @Override
    public Either<OpSupport, Void> gatherRowsScale(TensorRef output, TensorRef embeddings,
            int[] inputIds, float scale) {
        if (output.dims() != 2 || embeddings.dims() != 2
                || output.shape().first() != inputIds.length
                || output.shape().last() != embeddings.shape().last()) {
            return Either.Left(OpSupport.Unsupported);
        }
        for (int row = 0; row < inputIds.length; row++) {
            int token = inputIds[row];
            if (token < 0 || token >= embeddings.shape().first()) {
                throw new IllegalArgumentException("Input id out of bounds");
            }
            for (int column = 0; column < embeddings.shape().last(); column++) {
                output.set(embeddings.get(token, column) * scale, row, column);
            }
        }
        return Either.Right(null);
    }

    private void copySameDType(TensorRef input, TensorRef output) {
        Preconditions.checkArgument(input.dims() == 2 && output.dims() == 2,
                "Dense storage copies require rank-2 tensors");
        long rowBytes = switch (input.dType()) {
            case Q4 -> input.shape().last() / 2L;
            default -> (long) input.shape().last() * input.dType().size();
        };
        for (int row = 0; row < input.shape().first(); row++) {
            output.memorySegment().asSlice(memoryOffset(output, row, 0), rowBytes)
                    .copyFrom(input.memorySegment().asSlice(memoryOffset(input, row, 0), rowBytes));
        }
        if (input.dType() == DType.I8) {
            copySidecarRows(Q8Layout.scale(input), Q8Layout.scale(output));
        } else if (input.dType() == DType.Q4) {
            copySidecarRows(Q4Layout.scale(input), Q4Layout.scale(output));
        }
    }

    private void copySidecarRows(TensorRef input, TensorRef output) {
        Preconditions.checkArgument(input != null && output != null, "Quantized tensors require scale sidecars");
        long rowBytes = (long) input.shape().last() * DType.F32.size();
        for (int row = 0; row < input.shape().first(); row++) {
            output.memorySegment().asSlice(memoryOffset(output, row, 0), rowBytes)
                    .copyFrom(input.memorySegment().asSlice(memoryOffset(input, row, 0), rowBytes));
        }
    }

    private void reshapeF32ToBF16(TensorRef input, TensorRef output) {
        Tensor inputTensor = input.underlying();
        Tensor outputTensor = output.underlying();
        for (int row = 0; row < input.shape().first(); row++) {
            reshapeF32ToBF16Row(input, output, row);
        }
    }

    private void reshapeF32ToBF16Row(TensorRef input, TensorRef output, int row) {
        Tensor inputTensor = input.underlying();
        Tensor outputTensor = output.underlying();
        int column = 0;
        int upperBound = F32_BF16_SPECIES.loopBound(input.shape().last());
        for (; column < upperBound; column += F32_BF16_SPECIES.length()) {
                FloatVector values = FloatVector.fromMemorySegment(F32_BF16_SPECIES, inputTensor.getMemorySegment(),
                        memoryOffset(input, row, column), ByteOrder.LITTLE_ENDIAN);
                IntVector bits = values.reinterpretAsInts();
                IntVector rounded = bits.add(BF16_ROUND_BIAS)
                        .add(bits.lanewise(VectorOperators.LSHR, BF16_BYTE_SHIFT_256)
                                .lanewise(VectorOperators.AND, BF16_ROUND_LSB_MASK));
                var bf16 = rounded.lanewise(VectorOperators.LSHR, BF16_BYTE_SHIFT_256)
                        .convertShape(VectorOperators.I2S, BF16_SPECIES, 0);
                ((ShortVector) bf16).intoMemorySegment(outputTensor.getMemorySegment(), memoryOffset(output, row, column),
                        ByteOrder.LITTLE_ENDIAN);
            }
        for (; column < input.shape().last(); column++) {
                outputTensor.set(inputTensor.get(row, column), row, column);
        }
    }

    private void reshapeBF16ToF32(TensorRef input, TensorRef output) {
        Tensor inputTensor = input.underlying();
        Tensor outputTensor = output.underlying();
        for (int row = 0; row < input.shape().first(); row++) {
            reshapeBF16ToF32Row(input, output, row);
        }
    }

    private void reshapeBF16ToF32Row(TensorRef input, TensorRef output, int row) {
        Tensor inputTensor = input.underlying();
        Tensor outputTensor = output.underlying();
        int column = 0;
        int upperBound = F32_BF16_SPECIES.loopBound(input.shape().last());
        for (; column < upperBound; column += F32_BF16_SPECIES.length()) {
                var values = ShortVector.fromMemorySegment(BF16_SPECIES, inputTensor.getMemorySegment(),
                                memoryOffset(input, row, column), ByteOrder.LITTLE_ENDIAN)
                        .convertShape(VectorOperators.S2I, IntVector.SPECIES_256, 0)
                        .lanewise(VectorOperators.LSHL, BF16_BYTE_SHIFT_256)
                        .reinterpretAsFloats();
                values.intoMemorySegment(outputTensor.getMemorySegment(), memoryOffset(output, row, column),
                        ByteOrder.LITTLE_ENDIAN);
            }
        for (; column < input.shape().last(); column++) {
                outputTensor.set(inputTensor.get(row, column), row, column);
        }
    }

    private void reshapeF16ToF32(TensorRef input, TensorRef output) {
        for (int row = 0; row < input.shape().first(); row++) {
            int column = 0;
            int upperBound = F16_INT_SPECIES.loopBound(input.shape().last());
            for (; column < upperBound; column += F16_INT_SPECIES.length()) {
                IntVector bits = f16ToFloatBits(ShortVector.fromMemorySegment(BF16_SPECIES,
                        input.underlying().getMemorySegment(), memoryOffset(input, row, column), ByteOrder.LITTLE_ENDIAN));
                bits.reinterpretAsFloats().intoMemorySegment(output.underlying().getMemorySegment(),
                        memoryOffset(output, row, column), ByteOrder.LITTLE_ENDIAN);
            }
            for (; column < input.shape().last(); column++) {
                output.underlying().set(input.underlying().get(row, column), row, column);
            }
        }
    }

    private void reshapeF16ToBF16(TensorRef input, TensorRef output) {
        for (int row = 0; row < input.shape().first(); row++) {
            int column = 0;
            int upperBound = F16_INT_SPECIES.loopBound(input.shape().last());
            for (; column < upperBound; column += F16_INT_SPECIES.length()) {
                IntVector bits = f16ToFloatBits(ShortVector.fromMemorySegment(BF16_SPECIES,
                        input.underlying().getMemorySegment(), memoryOffset(input, row, column), ByteOrder.LITTLE_ENDIAN));
                IntVector rounded = roundFloatBitsToBf16(bits);
                ((ShortVector) rounded.lanewise(VectorOperators.LSHR, 16)
                        .convertShape(VectorOperators.I2S, BF16_SPECIES, 0))
                        .intoMemorySegment(output.underlying().getMemorySegment(), memoryOffset(output, row, column),
                                ByteOrder.LITTLE_ENDIAN);
            }
            for (; column < input.shape().last(); column++) {
                output.underlying().set(input.underlying().get(row, column), row, column);
            }
        }
    }

    private void reshapeF32ToF16(TensorRef input, TensorRef output) {
        for (int row = 0; row < input.shape().first(); row++) {
            int column = 0;
            int upperBound = F16_INT_SPECIES.loopBound(input.shape().last());
            for (; column < upperBound; column += F16_INT_SPECIES.length()) {
                FloatVector values = FloatVector.fromMemorySegment(F32_BF16_SPECIES,
                        input.underlying().getMemorySegment(), memoryOffset(input, row, column), ByteOrder.LITTLE_ENDIAN);
                floatBitsToF16(values.reinterpretAsInts()).intoMemorySegment(output.underlying().getMemorySegment(),
                        memoryOffset(output, row, column), ByteOrder.LITTLE_ENDIAN);
            }
            for (; column < input.shape().last(); column++) {
                output.underlying().set(input.underlying().get(row, column), row, column);
            }
        }
    }

    private void reshapeBF16ToF16(TensorRef input, TensorRef output) {
        for (int row = 0; row < input.shape().first(); row++) {
            int column = 0;
            int upperBound = F16_INT_SPECIES.loopBound(input.shape().last());
            for (; column < upperBound; column += F16_INT_SPECIES.length()) {
                ShortVector values = ShortVector.fromMemorySegment(BF16_SPECIES,
                        input.underlying().getMemorySegment(), memoryOffset(input, row, column), ByteOrder.LITTLE_ENDIAN);
                IntVector bits = ((IntVector) values.convertShape(VectorOperators.S2I, F16_INT_SPECIES, 0))
                        .lanewise(VectorOperators.LSHL, 16);
                floatBitsToF16(bits).intoMemorySegment(output.underlying().getMemorySegment(),
                        memoryOffset(output, row, column), ByteOrder.LITTLE_ENDIAN);
            }
            for (; column < input.shape().last(); column++) {
                output.underlying().set(input.underlying().get(row, column), row, column);
            }
        }
    }

    private IntVector f16ToFloatBits(ShortVector values) {
        IntVector half = ((IntVector) values.convertShape(VectorOperators.S2I, F16_INT_SPECIES, 0))
                .lanewise(VectorOperators.AND, 0xffff);
        IntVector sign = half.lanewise(VectorOperators.AND, 0x8000).lanewise(VectorOperators.LSHL, 16);
        IntVector exponent = half.lanewise(VectorOperators.LSHR, 10).lanewise(VectorOperators.AND, 0x1f);
        IntVector mantissa = half.lanewise(VectorOperators.AND, 0x3ff);

        IntVector normal = exponent.add(112).lanewise(VectorOperators.LSHL, 23)
                .or(mantissa.lanewise(VectorOperators.LSHL, 13));

        IntVector subnormalMantissa = mantissa;
        IntVector subnormalShift = IntVector.zero(F16_INT_SPECIES);
        for (int i = 0; i < 10; i++) {
            VectorMask<Integer> needsShift = subnormalMantissa.compare(VectorOperators.LT, 0x400);
            subnormalMantissa = subnormalMantissa.lanewise(VectorOperators.LSHL, 1, needsShift);
            subnormalShift = subnormalShift.sub(1, needsShift);
        }
        IntVector subnormal = subnormalShift.add(103).lanewise(VectorOperators.LSHL, 23)
                .or(subnormalMantissa.lanewise(VectorOperators.AND, 0x3ff).lanewise(VectorOperators.LSHL, 13));
        IntVector special = IntVector.broadcast(F16_INT_SPECIES, 0x7f800000)
                .or(mantissa.lanewise(VectorOperators.LSHL, 13));

        VectorMask<Integer> isZero = exponent.compare(VectorOperators.EQ, 0).and(mantissa.compare(VectorOperators.EQ, 0));
        VectorMask<Integer> isSubnormal = exponent.compare(VectorOperators.EQ, 0).and(mantissa.compare(VectorOperators.NE, 0));
        VectorMask<Integer> isSpecial = exponent.compare(VectorOperators.EQ, 31);
        IntVector result = normal.blend(subnormal, isSubnormal).blend(special, isSpecial).blend(sign, isZero);
        return result.or(sign);
    }

    private static IntVector roundFloatBitsToBf16(IntVector bits) {
        return bits.add(BF16_ROUND_BIAS)
                .add(bits.lanewise(VectorOperators.LSHR, 16).lanewise(VectorOperators.AND, BF16_ROUND_LSB_MASK));
    }

    private ShortVector floatBitsToF16(IntVector bits) {
        IntVector sign = bits.lanewise(VectorOperators.LSHR, 16).lanewise(VectorOperators.AND, 0x8000);
        IntVector absolute = bits.lanewise(VectorOperators.AND, 0x7fffffff);
        IntVector normal = bits.sub(0x38000000).add(0x00000fff)
                .add(bits.lanewise(VectorOperators.LSHR, 13).lanewise(VectorOperators.AND, 1))
                .lanewise(VectorOperators.LSHR, 13).lanewise(VectorOperators.AND, 0x7fff);
        VectorMask<Integer> overflow = absolute.compare(VectorOperators.GE, 0x47800000);
        VectorMask<Integer> nan = absolute.compare(VectorOperators.GT, 0x7f800000);
        VectorMask<Integer> underflow = absolute.compare(VectorOperators.LT, 0x33000000);
        VectorMask<Integer> subnormal = absolute.compare(VectorOperators.LT, 0x38800000);
        IntVector subnormalMantissa = absolute.lanewise(VectorOperators.AND, 0x7fffff).or(0x800000);
        IntVector shift = IntVector.broadcast(F16_INT_SPECIES, 126)
                .sub(absolute.lanewise(VectorOperators.LSHR, 23));
        IntVector subnormalHalfway = IntVector.broadcast(F16_INT_SPECIES, 1)
                .lanewise(VectorOperators.LSHL, shift.sub(1));
        IntVector subnormalRounding = subnormalHalfway.sub(1)
                .add(subnormalMantissa.lanewise(VectorOperators.LSHR, shift)
                        .lanewise(VectorOperators.AND, 1));
        IntVector subnormalValue = subnormalMantissa.add(subnormalRounding)
                .lanewise(VectorOperators.LSHR, shift);
        IntVector infinity = IntVector.broadcast(F16_INT_SPECIES, 0x7c00);
        IntVector nanValue = infinity.or(absolute.lanewise(VectorOperators.LSHR, 13)
                .lanewise(VectorOperators.AND, 0x3ff));
        IntVector result = normal.blend(subnormalValue, subnormal).blend(IntVector.zero(F16_INT_SPECIES), underflow)
                .blend(infinity, overflow).blend(nanValue, nan)
                .or(sign);
        return (ShortVector) result.convertShape(VectorOperators.I2S, BF16_SPECIES, 0);
    }

    private void reshapeToI8(TensorRef input, TensorRef output) {
        TensorRef scale = Q8Layout.scale(output);
        Preconditions.checkArgument(scale != null, "I8 output must have scale sidecar");
        if (input.dType() == DType.F32) {
            reshapeF32ToI8(input, output, scale);
            return;
        }
        reshapeDenseToI8Scalar(input, output, scale);
    }

    private void reshapeF32ToI8(TensorRef input, TensorRef output, TensorRef scale) {
        Tensor inputTensor = input.underlying();
        MemorySegment inputSegment = inputTensor.getMemorySegment();
        MemorySegment outputSegment = output.underlying().getMemorySegment();
        for (int row = 0; row < input.shape().first(); row++) {
            for (int column = 0; column < input.shape().last(); column += Q8Layout.BLOCK_SIZE) {
                FloatVector v0 = FloatVector.fromMemorySegment(Q8_FLOAT_SPECIES, inputSegment,
                        memoryOffset(input, row, column), ByteOrder.LITTLE_ENDIAN);
                FloatVector v1 = FloatVector.fromMemorySegment(Q8_FLOAT_SPECIES, inputSegment,
                        memoryOffset(input, row, column + Q8Layout.BLOCK_SIZE / 2), ByteOrder.LITTLE_ENDIAN);
                float max = v0.abs().max(v1.abs()).reduceLanes(VectorOperators.MAX);
                float inverse = 127f / max;
                float factor = inverse != 0.0f ? 1.0f / inverse : 0.0f;
                scale.underlying().set(factor, row, Q8Layout.scaleColumn(column));

                FloatVector q0 = v0.mul(FloatVector.broadcast(Q8_FLOAT_SPECIES, inverse));
                FloatVector q1 = v1.mul(FloatVector.broadcast(Q8_FLOAT_SPECIES, inverse));
                long out0 = memoryOffset(output, row, column);
                long out1 = memoryOffset(output, row, column + Q8Layout.BLOCK_SIZE / 2);
                for (int lane = 0; lane < Q8_FLOAT_SPECIES.length(); lane++) {
                    outputSegment.set(ValueLayout.JAVA_BYTE, out0 + lane, (byte) Math.round(q0.lane(lane)));
                    outputSegment.set(ValueLayout.JAVA_BYTE, out1 + lane, (byte) Math.round(q1.lane(lane)));
                }
            }
        }
    }

    private void reshapeDenseToI8Scalar(TensorRef input, TensorRef output, TensorRef scale) {
        for (int row = 0; row < input.shape().first(); row++) {
            for (int column = 0; column < input.shape().last(); column += Q8Layout.BLOCK_SIZE) {
                float max = Float.MIN_VALUE;
                for (int i = 0; i < Q8Layout.BLOCK_SIZE; i++) {
                    float value = input.underlying().get(row, column + i);
                    float abs = value < 0 ? -value : value;
                    if (abs > max) {
                        max = abs;
                    }
                }
                float inverse = 127f / max;
                float factor = inverse != 0.0f ? 1.0f / inverse : 0.0f;
                scale.underlying().set(factor, row, Q8Layout.scaleColumn(column));
                for (int i = 0; i < Q8Layout.BLOCK_SIZE; i++) {
                    output.set(input.underlying().get(row, column + i), row, column + i);
                }
            }
        }
    }

    private void reshapeToQ4(TensorRef input, TensorRef output) {
        TensorRef scale = Q4Layout.scale(output);
        Preconditions.checkArgument(scale != null, "Q4 output must have scale sidecar");
        Q4Tensor outputTensor = (Q4Tensor) output.underlying();
        for (int row = 0; row < input.shape().first(); row++) {
            for (int column = 0; column < input.shape().last(); column += Q4Layout.BLOCK_SIZE) {
                float max = Float.MIN_VALUE;
                float amax = Float.MIN_VALUE;
                for (int i = 0; i < Q4Layout.BLOCK_SIZE; i++) {
                    float value = input.underlying().get(row, column + i);
                    float abs = value < 0 ? -value : value;
                    if (abs > amax) {
                        max = value;
                        amax = abs;
                    }
                }
                float factor = max / -8.0f;
                float inverse = factor != 0.0f ? 1.0f / factor : 0.0f;
                scale.underlying().set(factor, row, Q4Layout.blockIndex(column));
                for (int i = 0; i < Q4Layout.HALF_BLOCK; i++) {
                    int low = q4Nibble(input.underlying().get(row, column + i) * inverse);
                    int high = q4Nibble(input.underlying().get(row, column + Q4Layout.HALF_BLOCK + i) * inverse);
                    outputTensor.setPackedByte((byte) (low | (high << 4)), row, Q4Layout.blockIndex(column), i);
                }
            }
        }
    }

    private void reshapeQuantizedToDense(TensorRef input, TensorRef output) {
        if (output.dType() == DType.F32) {
            for (int row = 0; row < input.shape().first(); row++) {
                for (int column = 0; column < input.shape().last(); column++) {
                    output.underlying().set(input.underlying().get(row, column), row, column);
                }
            }
            return;
        }
        TensorRef f32 = new Lighter().allocate(DType.F32, input.shape());
        try {
            reshapeQuantizedToDense(input, f32);
            reshapeF32ToBF16(f32, output);
        } finally {
            f32.close();
        }
    }

    private int q4Nibble(float value) {
        return Math.min(15, (byte) (value + 8.5f));
    }

    @Override
    public Either<OpSupport, Void> multiplyAccumulate(TensorRef a, TensorRef b, int offset, int length) {
        if (!TensorLayouts.supportsCpuRowMajorKernel(a)
                || !TensorLayouts.supportsCpuRowMajorKernel(b)) {
            return Either.Left(OpSupport.Unsupported);
        }
        if (a.dType() == DType.BF16 && b.dType() == DType.BF16) {
            Preconditions.checkArgument(a.dims() == b.dims());
            Preconditions.checkArgument(a.shape().last() == b.shape().last());
            Preconditions.checkArgument(b.shape().first() == 1 || a.shape().first() == b.shape().first());
            Preconditions.checkArgument(offset >= 0 && length >= 0 && offset + length <= a.shape().last());
            int end = offset + length;
            for (int ai = 0; ai < a.shape().first(); ai++) {
                int bi = b.shape().first() > 1 ? ai : 0;
                int i = offset;
                int upperBound = offset + F32_BF16_SPECIES.loopBound(length);
                for (; i < upperBound; i += F32_BF16_SPECIES.length()) {
                    long aOffset = memoryOffset(a, ai, i);
                    long bOffset = memoryOffset(b, bi, i);
                    FloatVector va = bf16Vector(a, aOffset);
                    FloatVector vb = bf16Vector(b, bOffset);
                    storeBf16Vector(a, aOffset, va.mul(vb));
                }
                for (; i < end; i++) {
                    a.set(a.get(ai, i) * b.get(bi, i), ai, i);
                }
            }
            return Either.Right(null);
        }
        if (a.dType() != DType.F32 || b.dType() != DType.F32) {
            return Either.Left(OpSupport.Unsupported);
        }
        Tensor at = a.underlying();
        Tensor bt = b.underlying();

        Preconditions.checkArgument(a.dims() == b.dims());
        Preconditions.checkArgument(a.shape().last() == b.shape().last());
        Preconditions.checkArgument(b.shape().first() == 1 || a.shape().first() == b.shape().first());
        Preconditions.checkArgument(offset >= 0 && length >= 0 && offset + length <= a.shape().last());

        boolean isBatch = b.shape().first() > 1;
        int end = offset + length;
        for (int ai = 0; ai < a.shape().first(); ai++) {
            int bi = isBatch ? ai : 0;
            int i = offset;
            int upperBound = offset + F32_SPECIES.loopBound(length);
            for (; i < upperBound; i += F32_SPECIES.length()) {
                long aOffset = memoryOffset(a, ai, i);
                long bOffset = memoryOffset(b, bi, i);
                FloatVector va = FloatVector.fromMemorySegment(F32_SPECIES, at.getMemorySegment(), aOffset,
                        ByteOrder.LITTLE_ENDIAN);
                FloatVector vb = FloatVector.fromMemorySegment(F32_SPECIES, bt.getMemorySegment(), bOffset,
                        ByteOrder.LITTLE_ENDIAN);
                va.mul(vb).intoMemorySegment(at.getMemorySegment(), aOffset, ByteOrder.LITTLE_ENDIAN);
            }
            if (i < end) {
                VectorMask<Float> mask = F32_SPECIES.indexInRange(i, end);
                long aOffset = memoryOffset(a, ai, i);
                long bOffset = memoryOffset(b, bi, i);
                FloatVector va = FloatVector.fromMemorySegment(F32_SPECIES, at.getMemorySegment(), aOffset,
                        ByteOrder.LITTLE_ENDIAN, mask);
                FloatVector vb = FloatVector.fromMemorySegment(F32_SPECIES, bt.getMemorySegment(), bOffset,
                        ByteOrder.LITTLE_ENDIAN, mask);
                va.mul(vb).intoMemorySegment(at.getMemorySegment(), aOffset, ByteOrder.LITTLE_ENDIAN, mask);
            }
        }
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> batchDotProduct(BatchDotProduct operation) {
        TensorRef result = operation.result();
        TensorRef a = operation.a();
        TensorRef b = operation.b();
        if (!TensorLayouts.supportsCpuRowMajorKernel(result)
                || !TensorLayouts.supportsCpuRowMajorKernel(a)
                || !TensorLayouts.supportsCpuRowMajorKernel(b)) {
            return Either.Left(OpSupport.Unsupported);
        }
        if (result.dType() != DType.F32
                && !(result.dType() == DType.BF16 && a.dType() == DType.BF16 && b.dType() == DType.BF16)) {
            return Either.Left(OpSupport.Unsupported);
        }
        if (operation.kernel() == GemmKernel.ROW) {
            if (!supportsRow(operation)) {
                return Either.Left(OpSupport.Unsupported);
            }
            new RowDotProductGemmer(operation, providerPool).matmul();
            return Either.Right(null);
        }
        if (operation.kernel() == GemmKernel.CHUNK) {
            if ((a.dType() == DType.F32 || a.dType() == DType.I8) && b.dType() == DType.Q4) {
                return q4Aligned(operation) ? chunkedQ4(operation) : chunkedQ4Unaligned(operation);
            }
            if (a.dType() == DType.BF16 && b.dType() == DType.Q4) {
                return q4Aligned(operation) ? chunked(operation) : chunkedQ4Unaligned(operation);
            }
            return chunked(operation);
        }
        return runBatchKernel(operation);
    }

    private Either<OpSupport, Void> runBatchKernel(BatchDotProduct operation) {
        TensorRef result = operation.result();
        TensorRef a = operation.a();
        TensorRef b = operation.b();
        return switch (a.dType()) {
            case F32 -> switch (b.dType()) {
                case F32 -> {
                    new F32BatchDotProductGemmer(operation).matmul();
                    yield Either.Right(null);
                }
                case BF16 -> {
                    new F32BF16BatchDotProductGemmer(operation).matmul();
                    yield Either.Right(null);
                }
                case I8 -> {
                    TensorRef q8Scale = Q8Layout.scale(b);
                    if (q8Scale == null || !q8Aligned(operation)) {
                        yield Either.Left(OpSupport.Unsupported);
                    }
                    new F32Q8BatchDotProductGemmer(operation, q8Scale).matmul();
                    yield Either.Right(null);
                }
                case Q4 -> {
                    TensorRef q4Scale = Q4Layout.scale(b);
                    if (q4Scale == null || !q4Aligned(operation)) {
                        yield Either.Left(OpSupport.Unsupported);
                    }
                    new F32Q4BatchDotProductGemmer(operation, q4Scale).matmul();
                    yield Either.Right(null);
                }
                default -> Either.Left(OpSupport.Unsupported);
            };
            case BF16 -> switch (b.dType()) {
                case BF16 -> {
                    new BF16BF16BatchDotProductGemmer(operation).matmul();
                    yield Either.Right(null);
                }
                case Q4 -> {
                    TensorRef q4Scale = Q4Layout.scale(b);
                    if (q4Scale == null || !q4Aligned(operation)) {
                        yield Either.Left(OpSupport.Unsupported);
                    }
                    new BF16Q4BatchDotProductGemmer(operation, q4Scale).matmul();
                    yield Either.Right(null);
                }
                default -> Either.Left(OpSupport.Unsupported);
            };
            case I8 -> switch (b.dType()) {
                case Q4 -> {
                    TensorRef q8Scale = Q8Layout.scale(a);
                    TensorRef q4Scale = Q4Layout.scale(b);
                    if (q8Scale == null || q4Scale == null || !q4Aligned(operation)) {
                        yield Either.Left(OpSupport.Unsupported);
                    }
                    new I8Q4BatchDotProductGemmer(operation, q8Scale, q4Scale).matmul();
                    yield Either.Right(null);
                }
                default -> Either.Left(OpSupport.Unsupported);
            };
            default -> Either.Left(OpSupport.Unsupported);
        };
    }

    private Either<OpSupport, Void> chunked(BatchDotProduct operation) {
        TensorRef result = operation.result();
        TensorRef a = operation.a();
        TensorRef b = operation.b();
        boolean supported = result.dType() == DType.F32
                && ((a.dType() == DType.F32 && (b.dType() == DType.F32 || b.dType() == DType.BF16
                || b.dType() == DType.I8)) || (a.dType() == DType.BF16
                && (b.dType() == DType.BF16 || b.dType() == DType.Q4)));
        if (a.dType() == DType.BF16 && b.dType() == DType.BF16
                && (result.dType() == DType.F32 || result.dType() == DType.BF16)) {
            supported = true;
        }
        if (!supported || (b.dType() == DType.I8 && !q8Aligned(operation))) {
            return Either.Left(OpSupport.Unsupported);
        }
        if (b.dType() == DType.I8 && Q8Layout.scale(b) == null) {
            return Either.Left(OpSupport.Unsupported);
        }
        if (b.dType() == DType.Q4 && (Q4Layout.scale(b) == null || !q4Aligned(operation))) {
            return Either.Left(OpSupport.Unsupported);
        }
        int chunkSize = 64;
        int chunks = (operation.rowChunkSize() + chunkSize - 1) / chunkSize;
        Runnable[] work = new Runnable[chunks];
        for (int chunk = 0; chunk < chunks; chunk++) {
            int start = chunk * chunkSize;
            int count = Math.min(chunkSize, operation.rowChunkSize() - start);
            BatchDotProduct chunkOperation = new BatchDotProduct()
                    .result(result).a(a).b(b)
                    .aRowOffset(operation.aRowOffset())
                    .aColumnOffset(operation.aColumnOffset())
                    .bColumnOffset(operation.bColumnOffset())
                    .columnLength(operation.columnLength())
                    .resultRowOffset(operation.resultRowOffset())
                    .bRowOffset(operation.bRowOffset() + start)
                    .rowChunkSize(count);
            work[chunk] = () -> {
                Either<OpSupport, Void> outcome = runBatchKernel(chunkOperation);
                if (outcome.isLeft()) {
                    throw new IllegalStateException("Unsupported CHUNK GEMM");
                }
            };
        }
        if (operation.threading() == Threading.PROVIDER && chunks > 1) {
            ForkJoinTask<?>[] tasks = new ForkJoinTask<?>[chunks];
            for (int i = 0; i < chunks; i++) tasks[i] = providerPool.submit(work[i]);
            for (ForkJoinTask<?> task : tasks) task.join();
        } else {
            for (Runnable task : work) task.run();
        }
        return Either.Right(null);
    }

    private static boolean supportsRow(BatchDotProduct operation) {
        TensorRef result = operation.result();
        TensorRef a = operation.a();
        TensorRef b = operation.b();
        return TensorLayouts.supportsCpuRowMajorKernel(result)
                && TensorLayouts.supportsCpuRowMajorKernel(a) && TensorLayouts.supportsCpuRowMajorKernel(b)
                && ((a.dType() == DType.F32 && (b.dType() == DType.F32 || b.dType() == DType.BF16)
                && result.dType() == DType.F32)
                || (a.dType() == DType.BF16 && b.dType() == DType.BF16
                && (result.dType() == DType.F32 || result.dType() == DType.BF16))
                || (a.dType() == DType.BF16 && b.dType() == DType.F32
                && result.dType() == DType.F32));
    }

    private Either<OpSupport, Void> chunkedQ4(BatchDotProduct operation) {
        TensorRef result = operation.result();
        TensorRef input = operation.a();
        TensorRef weights = operation.b();
        if (result.dType() != DType.F32 || input.dType() != DType.F32 && input.dType() != DType.I8
                || weights.dType() != DType.Q4) {
            return Either.Left(OpSupport.Unsupported);
        }
        TensorRef inputScale = input.dType() == DType.I8 ? Q8Layout.scale(input) : null;
        TensorRef weightScale = Q4Layout.scale(weights);
        if (weightScale == null || input.dType() == DType.I8 && inputScale == null) {
            return Either.Left(OpSupport.Unsupported);
        }
        int chunkSize = 64;
        int chunks = (operation.rowChunkSize() + chunkSize - 1) / chunkSize;
        Runnable[] work = new Runnable[chunks];
        for (int chunk = 0; chunk < chunks; chunk++) {
            int start = chunk * chunkSize;
            int count = Math.min(chunkSize, operation.rowChunkSize() - start);
            work[chunk] = () -> runQ4Chunk(operation, input, weights, inputScale, weightScale, start, count);
        }
        if (operation.threading() == Threading.PROVIDER && chunks > 1) {
            ForkJoinTask<?>[] tasks = new ForkJoinTask<?>[chunks];
            for (int i = 0; i < chunks; i++) tasks[i] = providerPool.submit(work[i]);
            for (ForkJoinTask<?> task : tasks) task.join();
        } else {
            for (Runnable task : work) task.run();
        }
        return Either.Right(null);
    }

    private void runQ4Chunk(BatchDotProduct operation, TensorRef input, TensorRef weights,
            TensorRef inputScale, TensorRef weightScale, int start, int count) {
        int weightStart = operation.bRowOffset() + start;
        int outputStart = operation.resultRowOffset();
        if (input.dType() == DType.F32) {
            new F32Q4DotProductRowsGemmer(operation.result(), input, weights, weightScale,
                    operation.aColumnOffset(), operation.bColumnOffset(), operation.columnLength(),
                    weightStart, count, outputStart, (int) operation.result().shape().first(),
                    operation.aRowOffset()).matmul();
        } else {
            new I8Q4DotProductRowsGemmer(operation.result(), input, inputScale, weights, weightScale,
                    operation.aColumnOffset(), operation.bColumnOffset(), operation.columnLength(),
                    weightStart, count, outputStart, (int) operation.result().shape().first(),
                    operation.aRowOffset()).matmul();
        }
    }

    /** Scalar fallback for Q4 windows that do not start and end on Q4 blocks. */
    private Either<OpSupport, Void> chunkedQ4Unaligned(BatchDotProduct operation) {
        TensorRef result = operation.result();
        TensorRef input = operation.a();
        TensorRef weights = operation.b();
        if (result.dType() != DType.F32
                || (input.dType() != DType.F32 && input.dType() != DType.BF16)
                && input.dType() != DType.I8
                || weights.dType() != DType.Q4
                || Q4Layout.scale(weights) == null
                || input.dType() == DType.I8 && Q8Layout.scale(input) == null) {
            return Either.Left(OpSupport.Unsupported);
        }
        int bEnd = operation.bRowOffset() + operation.rowChunkSize();
        for (int resultRow = 0; resultRow < result.shape().first(); resultRow++) {
            int aRow = operation.aRowOffset() + resultRow;
            for (int bRow = operation.bRowOffset(); bRow < bEnd; bRow++) {
                float sum = 0.0f;
                for (int column = 0; column < operation.columnLength(); column++) {
                    sum += input.get(aRow, operation.aColumnOffset() + column)
                            * weights.get(bRow, operation.bColumnOffset() + column);
                }
                result.set(sum, resultRow, operation.resultRowOffset() + bRow);
            }
        }
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> dotProductRows(TensorRef output, TensorRef input, TensorRef weights,
            int inputStart, int inputLength, int weightRowStart, int weightRowCount, int outputColumnStart) {
        return dotProductRows(output, input, weights, inputStart, inputStart, inputLength, weightRowStart,
                weightRowCount, outputColumnStart);
    }

    @Override
    public Either<OpSupport, Void> dotProductRows(TensorRef output, TensorRef input, TensorRef weights,
            int inputColumnStart, int weightColumnStart, int columnLength, int weightRowStart,
            int weightRowCount, int outputColumnStart) {
        if (!TensorLayouts.supportsCpuRowMajorKernel(output)
                || !TensorLayouts.supportsCpuRowMajorKernel(input)
                || !TensorLayouts.supportsCpuRowMajorKernel(weights)) {
            return Either.Left(OpSupport.Unsupported);
        }
        if (output.dType() == DType.F32 && input.dType() == DType.I8 && weights.dType() == DType.Q4) {
            TensorRef inputScale = Q8Layout.scale(input);
            TensorRef weightScale = Q4Layout.scale(weights);
            if (inputScale == null || weightScale == null
                    || inputColumnStart % Q8Layout.BLOCK_SIZE != 0
                    || weightColumnStart % Q4Layout.BLOCK_SIZE != 0
                    || columnLength % Q8Layout.BLOCK_SIZE != 0) {
                return Either.Left(OpSupport.Unsupported);
            }
            new I8Q4DotProductRowsGemmer(output, input, inputScale, weights, weightScale,
                    inputColumnStart, weightColumnStart, columnLength, weightRowStart, weightRowCount,
                    outputColumnStart, (int) output.shape().first(), 0).matmul();
            return Either.Right(null);
        }
        if (output.dType() == DType.F32 && input.dType() == DType.F32 && weights.dType() == DType.Q4) {
            TensorRef weightScale = Q4Layout.scale(weights);
            if (weightScale == null
                    || weightColumnStart % Q4Layout.BLOCK_SIZE != 0
                    || columnLength % Q4Layout.BLOCK_SIZE != 0) {
                return Either.Left(OpSupport.Unsupported);
            }
            new F32Q4DotProductRowsGemmer(output, input, weights, weightScale,
                    inputColumnStart, weightColumnStart, columnLength, weightRowStart, weightRowCount,
                    outputColumnStart, (int) output.shape().first(), 0).matmul();
            return Either.Right(null);
        }
        if (output.dType() == DType.F32 && input.dType() == DType.F32 && weights.dType() == DType.BF16) {
            return batchDotProduct(new BatchDotProduct()
                    .result(output)
                    .a(input)
                    .b(weights)
                    .aColumnOffset(inputColumnStart)
                    .bColumnOffset(weightColumnStart)
                    .columnLength(columnLength)
                    .resultRowOffset(outputColumnStart - weightRowStart)
                    .bRowOffset(weightRowStart)
                    .rowChunkSize(weightRowCount));
        }
        if (output.dType() == DType.F32 && input.dType() == DType.BF16
                && weights.dType() == DType.BF16) {
            return batchDotProduct(new BatchDotProduct()
                    .result(output)
                    .a(input)
                    .b(weights)
                    .aColumnOffset(inputColumnStart)
                    .bColumnOffset(weightColumnStart)
                    .columnLength(columnLength)
                    .resultRowOffset(outputColumnStart - weightRowStart)
                    .bRowOffset(weightRowStart)
                    .rowChunkSize(weightRowCount));
        }
        if (output.dType() == DType.F32 && input.dType() == DType.BF16
                && weights.dType() == DType.F32) {
            return batchDotProduct(new BatchDotProduct()
                    .result(output)
                    .a(input)
                    .b(weights)
                    .aColumnOffset(inputColumnStart)
                    .bColumnOffset(weightColumnStart)
                    .columnLength(columnLength)
                    .resultRowOffset(outputColumnStart - weightRowStart)
                    .bRowOffset(weightRowStart)
                    .rowChunkSize(weightRowCount)
                    .kernel(GemmKernel.ROW));
        }
        if (output.dType() == DType.F32 && input.dType() == DType.BF16 && weights.dType() == DType.Q4) {
            return batchDotProduct(new BatchDotProduct()
                    .result(output)
                    .a(input)
                    .b(weights)
                    .aColumnOffset(inputColumnStart)
                    .bColumnOffset(weightColumnStart)
                    .columnLength(columnLength)
                    .resultRowOffset(outputColumnStart - weightRowStart)
                    .bRowOffset(weightRowStart)
                    .rowChunkSize(weightRowCount));
        }
        if (output.dType() != DType.F32 || input.dType() != DType.F32
                || (weights.dType() != DType.F32 && weights.dType() != DType.I8)) {
            return Either.Left(OpSupport.Unsupported);
        }
        return batchDotProduct(new BatchDotProduct()
                .result(output)
                .a(input)
                .b(weights)
                .aColumnOffset(inputColumnStart)
                .bColumnOffset(weightColumnStart)
                .columnLength(columnLength)
                .resultRowOffset(outputColumnStart - weightRowStart)
                .bRowOffset(weightRowStart)
                .rowChunkSize(weightRowCount));
    }

    @Override
    public Either<OpSupport, Void> dotProductRows(TensorRef output, TensorRef input, TensorRef weights,
            int inputColumnStart, int weightColumnStart, int columnLength, int weightRowStart,
            int weightRowCount, int outputColumnStart, Threading threading) {
        if (threading == Threading.PROVIDER && output.dType() == DType.F32
                && input.dType() == DType.F32 && weights.dType() == DType.Q4) {
            TensorRef scale = Q4Layout.scale(weights);
            if (scale != null && inputColumnStart % Q4Layout.BLOCK_SIZE == 0
                    && weightColumnStart % Q4Layout.BLOCK_SIZE == 0
                    && columnLength % Q4Layout.BLOCK_SIZE == 0) {
                new F32Q4DotProductRowsGemmer(output, input, weights, scale, inputColumnStart,
                        weightColumnStart, columnLength, weightRowStart, weightRowCount, outputColumnStart,
                        (int) output.shape().first(), 0)
                        .matmul(providerPool);
                return Either.Right(null);
            }
        }
        if (threading == Threading.PROVIDER && output.dType() == DType.F32
                && input.dType() == DType.I8 && weights.dType() == DType.Q4) {
            TensorRef inputScale = Q8Layout.scale(input);
            TensorRef weightScale = Q4Layout.scale(weights);
            if (inputScale != null && weightScale != null && inputColumnStart % Q8Layout.BLOCK_SIZE == 0
                    && weightColumnStart % Q4Layout.BLOCK_SIZE == 0
                    && columnLength % Q8Layout.BLOCK_SIZE == 0) {
                new I8Q4DotProductRowsGemmer(output, input, inputScale, weights, weightScale,
                        inputColumnStart, weightColumnStart, columnLength, weightRowStart, weightRowCount,
                        outputColumnStart, (int) output.shape().first(), 0).matmul(providerPool);
                return Either.Right(null);
            }
        }
        return dotProductRows(output, input, weights, inputColumnStart, weightColumnStart, columnLength,
                weightRowStart, weightRowCount, outputColumnStart);
    }

    @Override
    public Either<OpSupport, Void> saxpy(float alpha, TensorRef x, TensorRef y, int xOffset, int yOffset,
            int length) {
        if (!TensorLayouts.supportsCpuRowMajorKernel(x) || !TensorLayouts.supportsCpuRowMajorKernel(y)) {
            return Either.Left(OpSupport.Unsupported);
        }
        if (x.dType() == DType.BF16 && y.dType() == DType.F32 && y.shape().first() == 1) {
            saxpyBF16F32(alpha, x, 0, y, 0, xOffset, yOffset, length);
            return Either.Right(null);
        }
        if (x.dType() == DType.BF16 && y.dType() == DType.BF16 && y.shape().first() == 1) {
            saxpyBF16BF16(alpha, x, 0, y, 0, xOffset, yOffset, length);
            return Either.Right(null);
        }
        if (x.dType() == DType.F32 && y.dType() == DType.BF16 && y.shape().first() == 1) {
            saxpyF32BF16(alpha, x, 0, y, 0, xOffset, yOffset, length);
            return Either.Right(null);
        }
        if (x.dType() != DType.F32 || y.dType() != DType.F32 || y.shape().first() != 1) {
            return Either.Left(OpSupport.Unsupported);
        }
        saxpyF32(alpha, x, 0, y, 0, xOffset, yOffset, length);
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> saxpy(TensorRef alpha, TensorRef x, TensorRef y, int xOffset, int yOffset,
            int length, int alphaOffset, int xRowOffset, int batchSize) {
        if (!TensorLayouts.supportsCpuRowMajorKernel(alpha)
                || !TensorLayouts.supportsCpuRowMajorKernel(x)
                || !TensorLayouts.supportsCpuRowMajorKernel(y)) {
            return Either.Left(OpSupport.Unsupported);
        }
        if (alpha.dType() == DType.BF16 && x.dType() == DType.BF16 && y.dType() == DType.BF16
                && y.shape().first() == 1) {
            for (int row = 0; row < batchSize; row++) {
                saxpyBF16BF16(alpha.get(0, alphaOffset + row), x, xRowOffset + row, y, 0,
                        xOffset, yOffset, length);
            }
            return Either.Right(null);
        }
        if (alpha.dType() == DType.F32 && x.dType() == DType.BF16 && y.dType() == DType.F32
                && y.shape().first() == 1) {
            for (int row = 0; row < batchSize; row++) {
                saxpyBF16F32(alpha.get(0, alphaOffset + row), x, xRowOffset + row, y, 0,
                        xOffset, yOffset, length);
            }
            return Either.Right(null);
        }
        if (alpha.dType() == DType.BF16 && x.dType() == DType.BF16 && y.dType() == DType.F32
                && y.shape().first() == 1) {
            for (int row = 0; row < batchSize; row++) {
                saxpyBF16F32(alpha.get(0, alphaOffset + row), x, xRowOffset + row, y, 0,
                        xOffset, yOffset, length);
            }
            return Either.Right(null);
        }
        if (alpha.dType() == DType.F32 && x.dType() == DType.BF16 && y.dType() == DType.BF16
                && y.shape().first() == 1) {
            for (int row = 0; row < batchSize; row++) {
                saxpyBF16BF16(alpha.get(0, alphaOffset + row), x, xRowOffset + row, y, 0,
                        xOffset, yOffset, length);
            }
            return Either.Right(null);
        }
        if (alpha.dType() == DType.F32 && x.dType() == DType.F32 && y.dType() == DType.BF16
                && y.shape().first() == 1) {
            for (int row = 0; row < batchSize; row++) {
                saxpyF32BF16(alpha.get(0, alphaOffset + row), x, xRowOffset + row, y, 0,
                        xOffset, yOffset, length);
            }
            return Either.Right(null);
        }
        if (alpha.dType() != DType.F32 || x.dType() != DType.F32 || y.dType() != DType.F32
                || y.shape().first() != 1) {
            return Either.Left(OpSupport.Unsupported);
        }
        for (int row = 0; row < batchSize; row++) {
            saxpyF32(alpha.get(0, alphaOffset + row), x, xRowOffset + row, y, 0,
                    xOffset, yOffset, length);
        }
        return Either.Right(null);
    }

    private static void saxpyBF16BF16(float alpha, TensorRef x, int xRow, TensorRef y, int yRow,
            int xOffset, int yOffset, int length) {
        VectorSpecies<Short> shortSpecies = BF16_SPECIES;
        VectorSpecies<Float> floatSpecies = F32_BF16_SPECIES;
        FloatVector factor = FloatVector.broadcast(floatSpecies, alpha);
        MemorySegment xSegment = x.memorySegment();
        MemorySegment ySegment = y.memorySegment();
        long xBase = x.memorySegmentOffset(x.shape().getOffset(xRow, xOffset));
        long yBase = y.memorySegmentOffset(y.shape().getOffset(yRow, yOffset));
        int upper = floatSpecies.loopBound(length);
        int column = 0;
        for (; column < upper; column += floatSpecies.length()) {
            long xAddress = xBase + (long) column * Short.BYTES;
            long yAddress = yBase + (long) column * Short.BYTES;
            FloatVector xValues = ShortVector.fromMemorySegment(shortSpecies, xSegment, xAddress,
                            ByteOrder.LITTLE_ENDIAN)
                    .convertShape(VectorOperators.S2I, IntVector.SPECIES_256, 0)
                    .lanewise(VectorOperators.LSHL, BF16_BYTE_SHIFT_256)
                    .reinterpretAsFloats();
            FloatVector yValues = ShortVector.fromMemorySegment(shortSpecies, ySegment, yAddress,
                            ByteOrder.LITTLE_ENDIAN)
                    .convertShape(VectorOperators.S2I, IntVector.SPECIES_256, 0)
                    .lanewise(VectorOperators.LSHL, BF16_BYTE_SHIFT_256)
                    .reinterpretAsFloats();
            IntVector bits = yValues.add(xValues.mul(factor)).reinterpretAsInts();
            IntVector rounded = bits.add(BF16_ROUND_BIAS)
                    .add(bits.lanewise(VectorOperators.LSHR, BF16_BYTE_SHIFT_256)
                            .lanewise(VectorOperators.AND, BF16_ROUND_LSB_MASK));
            ShortVector encoded = (ShortVector) rounded.lanewise(VectorOperators.LSHR, BF16_BYTE_SHIFT_256)
                    .convertShape(VectorOperators.I2S, shortSpecies, 0);
            encoded.intoMemorySegment(ySegment, yAddress, ByteOrder.LITTLE_ENDIAN);
        }
        for (; column < length; column++) {
            int xColumn = xOffset + column;
            int yColumn = yOffset + column;
            y.set(y.get(yRow, yColumn) + alpha * x.get(xRow, xColumn), yRow, yColumn);
        }
    }

    private static void saxpyF32BF16(float alpha, TensorRef x, int xRow, TensorRef y, int yRow,
            int xOffset, int yOffset, int length) {
        VectorSpecies<Float> floatSpecies = F32_BF16_SPECIES;
        VectorSpecies<Short> shortSpecies = BF16_SPECIES;
        FloatVector factor = FloatVector.broadcast(floatSpecies, alpha);
        MemorySegment xSegment = x.memorySegment();
        MemorySegment ySegment = y.memorySegment();
        long xBase = x.memorySegmentOffset(x.shape().getOffset(xRow, xOffset));
        long yBase = y.memorySegmentOffset(y.shape().getOffset(yRow, yOffset));
        int upper = floatSpecies.loopBound(length);
        int column = 0;
        for (; column < upper; column += floatSpecies.length()) {
            long xAddress = xBase + (long) column * Float.BYTES;
            long yAddress = yBase + (long) column * Short.BYTES;
            FloatVector values = FloatVector.fromMemorySegment(floatSpecies, xSegment, xAddress,
                    ByteOrder.LITTLE_ENDIAN);
            FloatVector target = ShortVector.fromMemorySegment(shortSpecies, ySegment, yAddress,
                    ByteOrder.LITTLE_ENDIAN)
                    .convertShape(VectorOperators.S2I, IntVector.SPECIES_256, 0)
                    .lanewise(VectorOperators.LSHL, BF16_BYTE_SHIFT_256)
                    .reinterpretAsFloats();
            IntVector bits = target.add(values.mul(factor)).reinterpretAsInts();
            ShortVector encoded = (ShortVector) roundFloatBitsToBf16(bits)
                    .lanewise(VectorOperators.LSHR, BF16_BYTE_SHIFT_256)
                    .convertShape(VectorOperators.I2S, shortSpecies, 0);
            encoded.intoMemorySegment(ySegment, yAddress, ByteOrder.LITTLE_ENDIAN);
        }
        for (; column < length; column++) {
            int xColumn = xOffset + column;
            int yColumn = yOffset + column;
            y.set(y.get(yRow, yColumn) + alpha * x.get(xRow, xColumn), yRow, yColumn);
        }
    }


    private static void saxpyF32(float alpha, TensorRef x, int xRow, TensorRef y, int yRow,
            int xOffset, int yOffset, int length) {
        FloatVector factor = FloatVector.broadcast(F32_SPECIES, alpha);
        MemorySegment xSegment = x.memorySegment();
        MemorySegment ySegment = y.memorySegment();
        long xBase = x.memorySegmentOffset(x.shape().getOffset(xRow, xOffset));
        long yBase = y.memorySegmentOffset(y.shape().getOffset(yRow, yOffset));
        int upper = F32_SPECIES.loopBound(length);
        int column = 0;
        for (; column < upper; column += F32_SPECIES.length()) {
            long xAddress = xBase + (long) column * Float.BYTES;
            long yAddress = yBase + (long) column * Float.BYTES;
            FloatVector values = FloatVector.fromMemorySegment(F32_SPECIES, xSegment, xAddress,
                    ByteOrder.LITTLE_ENDIAN);
            FloatVector target = FloatVector.fromMemorySegment(F32_SPECIES, ySegment, yAddress,
                    ByteOrder.LITTLE_ENDIAN);
            target.add(values.mul(factor)).intoMemorySegment(ySegment, yAddress, ByteOrder.LITTLE_ENDIAN);
        }
        if (column < length) {
            VectorMask<Float> mask = F32_SPECIES.indexInRange(column, length);
            long xAddress = xBase + (long) column * Float.BYTES;
            long yAddress = yBase + (long) column * Float.BYTES;
            FloatVector values = FloatVector.fromMemorySegment(F32_SPECIES, xSegment, xAddress,
                    ByteOrder.LITTLE_ENDIAN, mask);
            FloatVector target = FloatVector.fromMemorySegment(F32_SPECIES, ySegment, yAddress,
                    ByteOrder.LITTLE_ENDIAN, mask);
            target.add(values.mul(factor)).intoMemorySegment(ySegment, yAddress, ByteOrder.LITTLE_ENDIAN, mask);
        }
    }

    /** Applies vectorized BF16-to-F32 SAXPY, matching the legacy Panama provider semantics. */
    private static void saxpyBF16F32(float alpha, TensorRef x, int xRow, TensorRef y, int yRow,
            int xOffset, int yOffset, int length) {
        VectorSpecies<Short> shortSpecies = ShortVector.SPECIES_PREFERRED;
        VectorSpecies<Float> floatSpecies = FloatVector.SPECIES_PREFERRED;
        FloatVector factor = FloatVector.broadcast(floatSpecies, alpha);
        MemorySegment xSegment = x.memorySegment();
        MemorySegment ySegment = y.memorySegment();
        long xBase = x.memorySegmentOffset(x.shape().getOffset(xRow, xOffset));
        long yBase = y.memorySegmentOffset(y.shape().getOffset(yRow, yOffset));
        int upper = shortSpecies.loopBound(length);
        int column = 0;
        for (; column < upper; column += shortSpecies.length()) {
            long xAddress = xBase + (long) column * Short.BYTES;
            long yAddress = yBase + (long) column * Float.BYTES;
            ShortVector encoded = ShortVector.fromMemorySegment(shortSpecies, xSegment, xAddress,
                    ByteOrder.LITTLE_ENDIAN);
            FloatVector values0 = encoded.convertShape(VectorOperators.S2I, IntVector.SPECIES_PREFERRED, 0)
                    .lanewise(VectorOperators.LSHL, IntVector.broadcast(IntVector.SPECIES_PREFERRED, 16))
                    .reinterpretAsFloats();
            FloatVector values1 = encoded.convertShape(VectorOperators.S2I, IntVector.SPECIES_PREFERRED, 1)
                    .lanewise(VectorOperators.LSHL, IntVector.broadcast(IntVector.SPECIES_PREFERRED, 16))
                    .reinterpretAsFloats();
            FloatVector target0 = FloatVector.fromMemorySegment(floatSpecies, ySegment, yAddress,
                    ByteOrder.LITTLE_ENDIAN);
            FloatVector target1 = FloatVector.fromMemorySegment(floatSpecies, ySegment,
                    yAddress + (long) floatSpecies.length() * Float.BYTES, ByteOrder.LITTLE_ENDIAN);
            target0.add(values0.mul(factor)).intoMemorySegment(ySegment, yAddress, ByteOrder.LITTLE_ENDIAN);
            target1.add(values1.mul(factor)).intoMemorySegment(ySegment,
                    yAddress + (long) floatSpecies.length() * Float.BYTES, ByteOrder.LITTLE_ENDIAN);
        }
        for (; column < length; column++) {
            int xColumn = xOffset + column;
            int yColumn = yOffset + column;
            y.set(y.get(yRow, yColumn) + alpha * x.get(xRow, xColumn), yRow, yColumn);
        }
    }

    private static boolean q8Aligned(BatchDotProduct operation) {
        return operation.aColumnOffset() % Q8Layout.BLOCK_SIZE == 0
                && operation.bColumnOffset() % Q8Layout.BLOCK_SIZE == 0
                && operation.columnLength() % Q8Layout.BLOCK_SIZE == 0;
    }

    private static boolean q4Aligned(BatchDotProduct operation) {
        return operation.aColumnOffset() % Q4Layout.BLOCK_SIZE == 0
                && operation.bColumnOffset() % Q4Layout.BLOCK_SIZE == 0
                && operation.columnLength() % Q4Layout.BLOCK_SIZE == 0;
    }

    private static final class F32BatchDotProductGemmer {
        private final BatchDotProduct operation;

        private F32BatchDotProductGemmer(BatchDotProduct operation) {
            this.operation = operation;
        }

        private void matmul() {
            TensorRef result = operation.result();
            TensorRef a = operation.a();
            TensorRef b = operation.b();
            Tensor resultTensor = result.underlying();
            Tensor aTensor = a.underlying();
            Tensor bTensor = b.underlying();
            int bEnd = operation.bRowOffset() + operation.rowChunkSize();
            for (int resultRow = 0; resultRow < result.shape().first(); resultRow++) {
                int aRow = operation.aRowOffset() + resultRow;
                for (int bRow = operation.bRowOffset(); bRow < bEnd; bRow++) {
                    resultTensor.set(dot(a, b, aTensor, bTensor, aRow, bRow), resultRow,
                            bRow + operation.resultRowOffset());
                }
            }
        }

        private float dot(TensorRef a, TensorRef b, Tensor aTensor, Tensor bTensor, int aRow, int bRow) {
            FloatVector acc = FloatVector.zero(F32_SPECIES);
            int k = 0;
            int upperBound = F32_SPECIES.loopBound(operation.columnLength());
            for (; k < upperBound; k += F32_SPECIES.length()) {
                FloatVector av = FloatVector.fromMemorySegment(F32_SPECIES, aTensor.getMemorySegment(),
                        memoryOffset(a, aRow, operation.aColumnOffset() + k), ByteOrder.LITTLE_ENDIAN);
                FloatVector bv = FloatVector.fromMemorySegment(F32_SPECIES, bTensor.getMemorySegment(),
                        memoryOffset(b, bRow, operation.bColumnOffset() + k), ByteOrder.LITTLE_ENDIAN);
                acc = av.fma(bv, acc);
            }
            float sum = acc.reduceLanes(VectorOperators.ADD);
            for (; k < operation.columnLength(); k++) {
                sum += aTensor.get(aRow, operation.aColumnOffset() + k)
                        * bTensor.get(bRow, operation.bColumnOffset() + k);
            }
            return sum;
        }
    }

    private static final class F32Q8BatchDotProductGemmer {
        private final BatchDotProduct operation;
        private final TensorRef q8Scale;

        private F32Q8BatchDotProductGemmer(BatchDotProduct operation, TensorRef q8Scale) {
            this.operation = operation;
            this.q8Scale = q8Scale;
        }

        private void matmul() {
            TensorRef result = operation.result();
            TensorRef a = operation.a();
            TensorRef b = operation.b();
            Tensor resultTensor = result.underlying();
            Tensor aTensor = a.underlying();
            Tensor bTensor = b.underlying();
            int bEnd = operation.bRowOffset() + operation.rowChunkSize();
            for (int resultRow = 0; resultRow < result.shape().first(); resultRow++) {
                int aRow = operation.aRowOffset() + resultRow;
                for (int bRow = operation.bRowOffset(); bRow < bEnd; bRow++) {
                    resultTensor.set(dot(a, b, aTensor, bTensor, aRow, bRow), resultRow,
                            bRow + operation.resultRowOffset());
                }
            }
        }

        private float dot(TensorRef a, TensorRef b, Tensor aTensor, Tensor bTensor, int aRow, int bRow) {
            FloatVector acc0 = FloatVector.zero(Q8_FLOAT_SPECIES);
            FloatVector acc1 = FloatVector.zero(Q8_FLOAT_SPECIES);
            int aColumn = operation.aColumnOffset();
            int bColumn = operation.bColumnOffset();
            int end = operation.aColumnOffset() + operation.columnLength();
            for (; aColumn < end; aColumn += Q8Layout.BLOCK_SIZE, bColumn += Q8Layout.BLOCK_SIZE) {
                FloatVector scale = FloatVector.broadcast(Q8_FLOAT_SPECIES,
                        q8Scale.underlying().get(bRow, Q8Layout.scaleColumn(bColumn)));
                long bOffset0 = memoryOffset(b, bRow, bColumn);
                long bOffset1 = memoryOffset(b, bRow, bColumn + Q8Layout.BLOCK_SIZE / 2);
                ByteVector bytes0 = ByteVector.fromMemorySegment(Q8_BYTE_SPECIES, bTensor.getMemorySegment(),
                        bOffset0, ByteOrder.LITTLE_ENDIAN);
                ByteVector bytes1 = ByteVector.fromMemorySegment(Q8_BYTE_SPECIES, bTensor.getMemorySegment(),
                        bOffset1, ByteOrder.LITTLE_ENDIAN);
                FloatVector bv0 = ((FloatVector) bytes0.convertShape(VectorOperators.B2F, Q8_FLOAT_SPECIES, 0))
                        .mul(scale);
                FloatVector bv1 = ((FloatVector) bytes1.convertShape(VectorOperators.B2F, Q8_FLOAT_SPECIES, 0))
                        .mul(scale);
                FloatVector av0 = FloatVector.fromMemorySegment(Q8_FLOAT_SPECIES, aTensor.getMemorySegment(),
                        memoryOffset(a, aRow, aColumn), ByteOrder.LITTLE_ENDIAN);
                FloatVector av1 = FloatVector.fromMemorySegment(Q8_FLOAT_SPECIES, aTensor.getMemorySegment(),
                        memoryOffset(a, aRow, aColumn + Q8Layout.BLOCK_SIZE / 2), ByteOrder.LITTLE_ENDIAN);
                acc0 = av0.fma(bv0, acc0);
                acc1 = av1.fma(bv1, acc1);
            }
            return acc0.add(acc1).reduceLanes(VectorOperators.ADD);
        }
    }

    private static final class RowDotProductGemmer {
        private final BatchDotProduct operation;
        private final ForkJoinPool providerPool;

        RowDotProductGemmer(BatchDotProduct operation, ForkJoinPool providerPool) {
            this.operation = operation;
            this.providerPool = providerPool;
        }

        void matmul() {
            if (operation.threading() == Threading.PROVIDER && operation.result().shape().first() > 1) {
                parallel();
            } else {
                for (int row = 0; row < operation.result().shape().first(); row++) {
                    row(row);
                }
            }
        }

        private void parallel() {
            int rows = (int) operation.result().shape().first();
            ForkJoinTask<?>[] tasks = new ForkJoinTask<?>[rows];
            for (int row = 0; row < rows; row++) {
                int resultRow = row;
                tasks[row] = providerPool.submit(() -> row(resultRow));
            }
            for (ForkJoinTask<?> task : tasks) {
                task.join();
            }
        }

        private void row(int resultRow) {
            int aRow = operation.aRowOffset() + resultRow;
            int end = operation.bRowOffset() + operation.rowChunkSize();
            for (int bRow = operation.bRowOffset(); bRow < end; bRow++) {
                operation.result().set(dot(aRow, bRow), resultRow,
                        operation.resultRowOffset() + bRow);
            }
        }

        private float dot(int aRow, int bRow) {
            TensorRef a = operation.a();
            TensorRef b = operation.b();
            FloatVector sum = FloatVector.zero(F32_BF16_SPECIES);
            int column = 0;
            int upper = F32_BF16_SPECIES.loopBound(operation.columnLength());
            if (a.dType() == DType.F32 && b.dType() == DType.F32) {
                for (; column < upper; column += F32_BF16_SPECIES.length()) {
                    FloatVector av = FloatVector.fromMemorySegment(F32_BF16_SPECIES, a.memorySegment(),
                            memoryOffset(a, aRow, operation.aColumnOffset() + column), ByteOrder.LITTLE_ENDIAN);
                    FloatVector bv = FloatVector.fromMemorySegment(F32_BF16_SPECIES, b.memorySegment(),
                            memoryOffset(b, bRow, operation.bColumnOffset() + column), ByteOrder.LITTLE_ENDIAN);
                    sum = av.fma(bv, sum);
                }
            } else if (a.dType() == DType.F32) {
                for (; column < upper; column += F32_BF16_SPECIES.length()) {
                    FloatVector av = FloatVector.fromMemorySegment(F32_BF16_SPECIES, a.memorySegment(),
                            memoryOffset(a, aRow, operation.aColumnOffset() + column), ByteOrder.LITTLE_ENDIAN);
                    sum = av.fma(bf16Vector(b, bRow, operation.bColumnOffset() + column), sum);
                }
            } else if (b.dType() == DType.F32) {
                for (; column < upper; column += F32_BF16_SPECIES.length()) {
                    FloatVector av = bf16Vector(a, aRow, operation.aColumnOffset() + column);
                    FloatVector bv = FloatVector.fromMemorySegment(F32_BF16_SPECIES, b.memorySegment(),
                            memoryOffset(b, bRow, operation.bColumnOffset() + column), ByteOrder.LITTLE_ENDIAN);
                    sum = av.fma(bv, sum);
                }
            } else {
                for (; column < upper; column += F32_BF16_SPECIES.length()) {
                    sum = bf16Vector(a, aRow, operation.aColumnOffset() + column)
                            .fma(bf16Vector(b, bRow, operation.bColumnOffset() + column), sum);
                }
            }
            float value = sum.reduceLanes(VectorOperators.ADD);
            for (; column < operation.columnLength(); column++) {
                value += a.get(aRow, operation.aColumnOffset() + column)
                        * b.get(bRow, operation.bColumnOffset() + column);
            }
            return value;
        }
    }

    private abstract static class BatchGemmer {
        final BatchDotProduct operation;

        BatchGemmer(BatchDotProduct operation) {
            this.operation = operation;
        }

        void matmul() {
            TensorRef result = operation.result();
            int bEnd = operation.bRowOffset() + operation.rowChunkSize();
            for (int resultRow = 0; resultRow < result.shape().first(); resultRow++) {
                int aRow = operation.aRowOffset() + resultRow;
                for (int bRow = operation.bRowOffset(); bRow < bEnd; bRow++) {
                    result.set(dot(aRow, bRow), resultRow, bRow + operation.resultRowOffset());
                }
            }
        }

        abstract float dot(int aRow, int bRow);
    }

    private static final class F32BF16BatchDotProductGemmer extends BatchGemmer {
        F32BF16BatchDotProductGemmer(BatchDotProduct operation) {
            super(operation);
        }

        @Override
        float dot(int aRow, int bRow) {
            TensorRef a = operation.a();
            TensorRef b = operation.b();
            FloatVector acc = FloatVector.zero(F32_BF16_SPECIES);
            int k = 0;
            int upperBound = F32_BF16_SPECIES.loopBound(operation.columnLength());
            for (; k < upperBound; k += F32_BF16_SPECIES.length()) {
                FloatVector av = FloatVector.fromMemorySegment(F32_BF16_SPECIES, a.memorySegment(),
                        memoryOffset(a, aRow, operation.aColumnOffset() + k), ByteOrder.LITTLE_ENDIAN);
                FloatVector bv = bf16Vector(b, bRow, operation.bColumnOffset() + k);
                acc = av.fma(bv, acc);
            }
            float sum = acc.reduceLanes(VectorOperators.ADD);
            for (; k < operation.columnLength(); k++) {
                sum += a.get(aRow, operation.aColumnOffset() + k) * b.get(bRow, operation.bColumnOffset() + k);
            }
            return sum;
        }
    }

    private static final class BF16BF16BatchDotProductGemmer extends BatchGemmer {
        BF16BF16BatchDotProductGemmer(BatchDotProduct operation) {
            super(operation);
        }

        @Override
        float dot(int aRow, int bRow) {
            TensorRef a = operation.a();
            TensorRef b = operation.b();
            FloatVector acc = FloatVector.zero(F32_BF16_SPECIES);
            int k = 0;
            int upperBound = F32_BF16_SPECIES.loopBound(operation.columnLength());
            for (; k < upperBound; k += F32_BF16_SPECIES.length()) {
                FloatVector av = bf16Vector(a, aRow, operation.aColumnOffset() + k);
                FloatVector bv = bf16Vector(b, bRow, operation.bColumnOffset() + k);
                acc = av.fma(bv, acc);
            }
            float sum = acc.reduceLanes(VectorOperators.ADD);
            for (; k < operation.columnLength(); k++) {
                sum += a.get(aRow, operation.aColumnOffset() + k) * b.get(bRow, operation.bColumnOffset() + k);
            }
            return sum;
        }
    }

    private static final class F32Q4BatchDotProductGemmer extends BatchGemmer {
        private final TensorRef weightScale;

        F32Q4BatchDotProductGemmer(BatchDotProduct operation, TensorRef weightScale) {
            super(operation);
            this.weightScale = weightScale;
        }

        @Override
        void matmul() {
            if (FloatVector.SPECIES_PREFERRED.vectorBitSize() <= 128) {
                matmulArm128();
                return;
            }
            super.matmul();
        }

        private void matmulArm128() {
            TensorRef result = operation.result();
            int end = operation.bRowOffset() + operation.rowChunkSize();
            for (int resultRow = 0; resultRow < result.shape().first(); resultRow++) {
                int inputRow = operation.aRowOffset() + resultRow;
                for (int weightRow = operation.bRowOffset(); weightRow < end; weightRow++) {
                    result.set(dotArm128(inputRow, weightRow), resultRow,
                            operation.resultRowOffset() + weightRow);
                }
            }
        }

        private float dotArm128(int inputRow, int weightRow) {
            TensorRef a = operation.a();
            TensorRef b = operation.b();
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_128);
            int inputColumn = operation.aColumnOffset();
            int weightColumn = operation.bColumnOffset();
            int end = operation.aColumnOffset() + operation.columnLength();
            for (; inputColumn < end;
                    inputColumn += Q4Layout.BLOCK_SIZE, weightColumn += Q4Layout.BLOCK_SIZE) {
                float scale = weightScale.get(weightRow, Q4Layout.blockIndex(weightColumn));
                ByteVector packedWeights = ByteVector.fromMemorySegment(ByteVector.SPECIES_128,
                        b.memorySegment(), memoryOffset(b, weightRow, weightColumn), ByteOrder.LITTLE_ENDIAN);
                ByteVector low = packedWeights.lanewise(VectorOperators.AND, Q4_MASK).sub(Q4_ZERO);
                ByteVector high = packedWeights.lanewise(VectorOperators.LSHR, Q4_SHIFT).sub(Q4_ZERO);
                FloatVector blockSum = FloatVector.zero(FloatVector.SPECIES_128);
                for (int part = 0; part < 4; part++) {
                    FloatVector inputPart = FloatVector.fromMemorySegment(FloatVector.SPECIES_128,
                            a.memorySegment(), memoryOffset(a, inputRow, inputColumn + part * 4),
                            ByteOrder.LITTLE_ENDIAN);
                    blockSum = inputPart.fma(low.castShape(FloatVector.SPECIES_128, part), blockSum);
                }
                for (int part = 0; part < 4; part++) {
                    FloatVector inputPart = FloatVector.fromMemorySegment(FloatVector.SPECIES_128,
                            a.memorySegment(), memoryOffset(a, inputRow,
                                    inputColumn + Q4Layout.HALF_BLOCK + part * 4), ByteOrder.LITTLE_ENDIAN);
                    blockSum = inputPart.fma(high.castShape(FloatVector.SPECIES_128, part), blockSum);
                }
                sum = blockSum.fma(FloatVector.broadcast(FloatVector.SPECIES_128, scale), sum);
            }
            return sum.reduceLanes(VectorOperators.ADD);
        }

        @Override
        float dot(int aRow, int bRow) {
            TensorRef a = operation.a();
            TensorRef b = operation.b();
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_512);
            int aColumn = operation.aColumnOffset();
            int bColumn = operation.bColumnOffset();
            int end = operation.aColumnOffset() + operation.columnLength();
            for (; aColumn < end; aColumn += Q4Layout.BLOCK_SIZE, bColumn += Q4Layout.BLOCK_SIZE) {
                float scale = weightScale.get(bRow, Q4Layout.blockIndex(bColumn));
                ByteVector packedWeights = ByteVector.fromMemorySegment(ByteVector.SPECIES_128, b.memorySegment(),
                        memoryOffset(b, bRow, bColumn), ByteOrder.LITTLE_ENDIAN);
                FloatVector low = (FloatVector) packedWeights.lanewise(VectorOperators.AND, Q4_MASK)
                        .sub(Q4_ZERO).convertShape(VectorOperators.B2F, FloatVector.SPECIES_512, 0);
                FloatVector high = (FloatVector) packedWeights.lanewise(VectorOperators.ASHR, Q4_SHIFT)
                        .lanewise(VectorOperators.AND, Q4_MASK).sub(Q4_ZERO)
                        .convertShape(VectorOperators.B2F, FloatVector.SPECIES_512, 0);
                FloatVector inputLow = FloatVector.fromMemorySegment(FloatVector.SPECIES_512, a.memorySegment(),
                        memoryOffset(a, aRow, aColumn), ByteOrder.LITTLE_ENDIAN);
                FloatVector inputHigh = FloatVector.fromMemorySegment(FloatVector.SPECIES_512, a.memorySegment(),
                        memoryOffset(a, aRow, aColumn + Q4Layout.HALF_BLOCK), ByteOrder.LITTLE_ENDIAN);
                sum = FloatVector.broadcast(FloatVector.SPECIES_512, scale)
                        .fma(low.mul(inputLow).add(high.mul(inputHigh)), sum);
            }
            return sum.reduceLanes(VectorOperators.ADD);
        }
    }

    private static final class BF16Q4BatchDotProductGemmer extends BatchGemmer {
        private final TensorRef weightScale;

        BF16Q4BatchDotProductGemmer(BatchDotProduct operation, TensorRef weightScale) {
            super(operation);
            this.weightScale = weightScale;
        }

        @Override
        float dot(int aRow, int bRow) {
            TensorRef a = operation.a();
            TensorRef b = operation.b();
            float sum = 0.0f;
            int aColumn = operation.aColumnOffset();
            int bColumn = operation.bColumnOffset();
            int end = operation.aColumnOffset() + operation.columnLength();
            for (; aColumn < end; aColumn += Q4Layout.BLOCK_SIZE, bColumn += Q4Layout.BLOCK_SIZE) {
                float scale = weightScale.get(bRow, Q4Layout.blockIndex(bColumn));
                ByteVector packedWeights = ByteVector.fromMemorySegment(ByteVector.SPECIES_128, b.memorySegment(),
                        memoryOffset(b, bRow, bColumn), ByteOrder.LITTLE_ENDIAN);
                ByteVector lowBytes = packedWeights.lanewise(VectorOperators.AND, Q4_MASK).sub(Q4_ZERO);
                ByteVector highBytes = packedWeights.lanewise(VectorOperators.ASHR, Q4_SHIFT)
                        .lanewise(VectorOperators.AND, Q4_MASK).sub(Q4_ZERO);
                FloatVector low0 = (FloatVector) lowBytes.convertShape(VectorOperators.B2F,
                        FloatVector.SPECIES_256, 0);
                FloatVector low1 = (FloatVector) lowBytes.convertShape(VectorOperators.B2F,
                        FloatVector.SPECIES_256, 1);
                FloatVector high0 = (FloatVector) highBytes.convertShape(VectorOperators.B2F,
                        FloatVector.SPECIES_256, 0);
                FloatVector high1 = (FloatVector) highBytes.convertShape(VectorOperators.B2F,
                        FloatVector.SPECIES_256, 1);
                sum += scale * low0.mul(bf16Vector(a, aRow, aColumn)).reduceLanes(VectorOperators.ADD);
                sum += scale * low1.mul(bf16Vector(a, aRow, aColumn + 8))
                        .reduceLanes(VectorOperators.ADD);
                sum += scale * high0.mul(bf16Vector(a, aRow, aColumn + Q4Layout.HALF_BLOCK))
                        .reduceLanes(VectorOperators.ADD);
                sum += scale * high1.mul(bf16Vector(a, aRow, aColumn + Q4Layout.HALF_BLOCK + 8))
                        .reduceLanes(VectorOperators.ADD);
            }
            return sum;
        }
    }

    private static final class I8Q4BatchDotProductGemmer extends BatchGemmer {
        private final TensorRef inputScale;
        private final TensorRef weightScale;

        I8Q4BatchDotProductGemmer(BatchDotProduct operation, TensorRef inputScale, TensorRef weightScale) {
            super(operation);
            this.inputScale = inputScale;
            this.weightScale = weightScale;
        }

        @Override
        float dot(int aRow, int bRow) {
            TensorRef a = operation.a();
            TensorRef b = operation.b();
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_512);
            int aColumn = operation.aColumnOffset();
            int bColumn = operation.bColumnOffset();
            int end = operation.aColumnOffset() + operation.columnLength();
            for (; aColumn < end; aColumn += Q8Layout.BLOCK_SIZE, bColumn += Q4Layout.BLOCK_SIZE) {
                float scale = inputScale.get(aRow, Q8Layout.scaleColumn(aColumn))
                        * weightScale.get(bRow, Q4Layout.blockIndex(bColumn));
                ByteVector inputLowBytes = ByteVector.fromMemorySegment(ByteVector.SPECIES_128, a.memorySegment(),
                        memoryOffset(a, aRow, aColumn), ByteOrder.LITTLE_ENDIAN);
                ByteVector inputHighBytes = ByteVector.fromMemorySegment(ByteVector.SPECIES_128, a.memorySegment(),
                        memoryOffset(a, aRow, aColumn + Q4Layout.HALF_BLOCK), ByteOrder.LITTLE_ENDIAN);
                ShortVector inputLow = (ShortVector) inputLowBytes
                        .convertShape(VectorOperators.B2S, ShortVector.SPECIES_256, 0);
                ShortVector inputHigh = (ShortVector) inputHighBytes
                        .convertShape(VectorOperators.B2S, ShortVector.SPECIES_256, 0);
                ByteVector packedWeights = ByteVector.fromMemorySegment(ByteVector.SPECIES_128, b.memorySegment(),
                        memoryOffset(b, bRow, bColumn), ByteOrder.LITTLE_ENDIAN);
                ShortVector low = (ShortVector) packedWeights.lanewise(VectorOperators.AND, Q4_MASK)
                        .sub(Q4_ZERO).convertShape(VectorOperators.B2S, ShortVector.SPECIES_256, 0);
                ShortVector high = (ShortVector) packedWeights.lanewise(VectorOperators.ASHR, Q4_SHIFT)
                        .lanewise(VectorOperators.AND, Q4_MASK).sub(Q4_ZERO)
                        .convertShape(VectorOperators.B2S, ShortVector.SPECIES_256, 0);
                ShortVector products = low.mul(inputLow).add(high.mul(inputHigh));
                FloatVector block = (FloatVector) products.convertShape(VectorOperators.S2F, FloatVector.SPECIES_512, 0);
                sum = FloatVector.broadcast(FloatVector.SPECIES_512, scale).fma(block, sum);
            }
            return sum.reduceLanes(VectorOperators.ADD);
        }
    }

    private static FloatVector bf16Vector(TensorRef tensor, int row, int column) {
        return ShortVector.fromMemorySegment(BF16_SPECIES, tensor.memorySegment(), memoryOffset(tensor, row, column),
                        ByteOrder.LITTLE_ENDIAN)
                .convertShape(VectorOperators.S2I, IntVector.SPECIES_256, 0)
                .lanewise(VectorOperators.AND, IntVector.broadcast(IntVector.SPECIES_256, 0xffff))
                .lanewise(VectorOperators.LSHL, BF16_BYTE_SHIFT_256)
                .reinterpretAsFloats();
    }

        private record I8Q4DotProductRowsGemmer(TensorRef output, TensorRef input, TensorRef inputScale,
            TensorRef weights, TensorRef weightScale, int inputColumnStart, int weightColumnStart,
            int columnLength, int weightRowStart, int weightRowCount, int outputColumnStart,
            int resultRowCount, int inputRowStart) {
        private void matmul() {
            for (int inputRow = 0; inputRow < resultRowCount; inputRow++) {
                row(inputRow);
            }
        }

        private void matmul(ForkJoinPool pool) {
            if (resultRowCount <= 1) {
                matmul();
                return;
            }
            int rows = resultRowCount;
            ForkJoinTask<?>[] tasks = new ForkJoinTask<?>[rows];
            for (int inputRow = 0; inputRow < rows; inputRow++) {
                int row = inputRow;
                tasks[inputRow] = pool.submit(() -> row(row));
            }
            for (ForkJoinTask<?> task : tasks) task.join();
        }

        private void row(int inputRow) {
            for (int row = 0; row < weightRowCount; row++) {
                int weightRow = weightRowStart + row;
                output.set(dot(inputRow + inputRowStart, weightRow), inputRow, outputColumnStart + row);
            }
        }

        private float dot(int inputRow, int weightRow) {
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_512);
            int inputColumn = inputColumnStart;
            int weightColumn = weightColumnStart;
            int end = inputColumnStart + columnLength;
            for (; inputColumn < end;
                    inputColumn += Q8Layout.BLOCK_SIZE, weightColumn += Q4Layout.BLOCK_SIZE) {
                float scale = inputScale.get(inputRow, Q8Layout.scaleColumn(inputColumn))
                        * weightScale.get(weightRow, Q4Layout.blockIndex(weightColumn));
                ByteVector inputLowBytes = ByteVector.fromMemorySegment(ByteVector.SPECIES_128,
                        input.memorySegment(), memoryOffset(input, inputRow, inputColumn), ByteOrder.LITTLE_ENDIAN);
                ByteVector inputHighBytes = ByteVector.fromMemorySegment(ByteVector.SPECIES_128,
                        input.memorySegment(), memoryOffset(input, inputRow,
                                inputColumn + Q4Layout.HALF_BLOCK), ByteOrder.LITTLE_ENDIAN);
                ShortVector inputLow = (ShortVector) inputLowBytes
                        .convertShape(VectorOperators.B2S, ShortVector.SPECIES_256, 0);
                ShortVector inputHigh = (ShortVector) inputHighBytes
                        .convertShape(VectorOperators.B2S, ShortVector.SPECIES_256, 0);
                ByteVector packedWeights = ByteVector.fromMemorySegment(ByteVector.SPECIES_128,
                        weights.memorySegment(), memoryOffset(weights, weightRow, weightColumn),
                        ByteOrder.LITTLE_ENDIAN);
                ShortVector low = (ShortVector) packedWeights.lanewise(VectorOperators.AND, Q4_MASK)
                        .sub(Q4_ZERO).convertShape(VectorOperators.B2S, ShortVector.SPECIES_256, 0);
                ShortVector high = (ShortVector) packedWeights.lanewise(VectorOperators.ASHR, Q4_SHIFT)
                        .lanewise(VectorOperators.AND, Q4_MASK).sub(Q4_ZERO)
                        .convertShape(VectorOperators.B2S, ShortVector.SPECIES_256, 0);
                ShortVector products = low.mul(inputLow).add(high.mul(inputHigh));
                FloatVector block = (FloatVector) products.convertShape(VectorOperators.S2F,
                        FloatVector.SPECIES_512, 0);
                sum = FloatVector.broadcast(FloatVector.SPECIES_512, scale).fma(block, sum);
            }
            return sum.reduceLanes(VectorOperators.ADD);
        }
    }

    private record F32Q4DotProductRowsGemmer(TensorRef output, TensorRef input, TensorRef weights,
            TensorRef weightScale, int inputColumnStart, int weightColumnStart, int columnLength,
            int weightRowStart, int weightRowCount, int outputColumnStart,
            int resultRowCount, int inputRowStart) {
        private void matmul() {
            for (int inputRow = 0; inputRow < resultRowCount; inputRow++) {
                row(inputRow);
            }
        }

        private void matmul(ForkJoinPool pool) {
            if (resultRowCount <= 1) {
                matmul();
                return;
            }
            int rows = resultRowCount;
            ForkJoinTask<?>[] tasks = new ForkJoinTask<?>[rows];
            for (int inputRow = 0; inputRow < rows; inputRow++) {
                int row = inputRow;
                tasks[inputRow] = pool.submit(() -> row(row));
            }
            for (ForkJoinTask<?> task : tasks) task.join();
        }

        private void row(int inputRow) {
            for (int row = 0; row < weightRowCount; row++) {
                int weightRow = weightRowStart + row;
                output.set(dot(inputRow + inputRowStart, weightRow), inputRow, outputColumnStart + row);
            }
        }

        private float dot(int inputRow, int weightRow) {
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_512);
            int inputColumn = inputColumnStart;
            int weightColumn = weightColumnStart;
            int end = inputColumnStart + columnLength;
            for (; inputColumn < end;
                    inputColumn += Q4Layout.BLOCK_SIZE, weightColumn += Q4Layout.BLOCK_SIZE) {
                float scale = weightScale.get(weightRow, Q4Layout.blockIndex(weightColumn));
                ByteVector packedWeights = ByteVector.fromMemorySegment(ByteVector.SPECIES_128,
                        weights.memorySegment(), memoryOffset(weights, weightRow, weightColumn),
                        ByteOrder.LITTLE_ENDIAN);
                FloatVector low = (FloatVector) packedWeights.lanewise(VectorOperators.AND, Q4_MASK)
                        .sub(Q4_ZERO).convertShape(VectorOperators.B2F, FloatVector.SPECIES_512, 0);
                FloatVector high = (FloatVector) packedWeights.lanewise(VectorOperators.ASHR, Q4_SHIFT)
                        .lanewise(VectorOperators.AND, Q4_MASK).sub(Q4_ZERO)
                        .convertShape(VectorOperators.B2F, FloatVector.SPECIES_512, 0);
                FloatVector inputLow = FloatVector.fromMemorySegment(FloatVector.SPECIES_512,
                        input.memorySegment(), memoryOffset(input, inputRow, inputColumn), ByteOrder.LITTLE_ENDIAN);
                FloatVector inputHigh = FloatVector.fromMemorySegment(FloatVector.SPECIES_512,
                        input.memorySegment(), memoryOffset(input, inputRow, inputColumn + Q4Layout.HALF_BLOCK),
                        ByteOrder.LITTLE_ENDIAN);
                FloatVector block = low.mul(inputLow).add(high.mul(inputHigh));
                sum = FloatVector.broadcast(FloatVector.SPECIES_512, scale).fma(block, sum);
            }
            return sum.reduceLanes(VectorOperators.ADD);
        }
    }

    @Override
    public Either<OpSupport, Void> scale(float factor, TensorRef target, int offset, int length) {
        if (!TensorLayouts.supportsCpuRowMajorKernel(target)) {
            return Either.Left(OpSupport.Unsupported);
        }
        Preconditions.checkArgument(offset >= 0 && length >= 0 && offset + length <= target.shape().last());
        if (target.dType() == DType.F32) {
            scaleF32(factor, target, offset, length);
            return Either.Right(null);
        }
        if (target.dType() == DType.BF16) {
            scaleBF16(factor, target, offset, length);
            return Either.Right(null);
        }
        if (target.dType() == DType.F16) {
            scaleF16(factor, target, offset, length);
            return Either.Right(null);
        }
        return Either.Left(OpSupport.Unsupported);
    }

    @Override
    public Either<OpSupport, Void> multiplyAll(float factor, TensorRef target) {
        Preconditions.checkArgument(target.dims() == 2, "multiplyAll expects a 2D tensor");
        return scale(factor, target, 0, target.shape().last());
    }

    private void scaleF16(float factor, TensorRef target, int offset, int length) {
        FloatVector scale = FloatVector.broadcast(F32_BF16_SPECIES, factor);
        int end = offset + length;
        int column = offset;
        int upperBound = offset + F16_INT_SPECIES.loopBound(length);
        for (int row = 0; row < target.shape().first(); row++) {
            column = offset;
            for (; column < upperBound; column += F16_INT_SPECIES.length()) {
                IntVector values = f16ToFloatBits(ShortVector.fromMemorySegment(BF16_SPECIES,
                        target.underlying().getMemorySegment(), memoryOffset(target, row, column), ByteOrder.LITTLE_ENDIAN));
                FloatVector scaled = values.reinterpretAsFloats().mul(scale);
                floatBitsToF16(scaled.reinterpretAsInts()).intoMemorySegment(target.underlying().getMemorySegment(),
                        memoryOffset(target, row, column), ByteOrder.LITTLE_ENDIAN);
            }
            for (; column < end; column++) {
                target.underlying().set(target.underlying().get(row, column) * factor, row, column);
            }
        }
    }

    private void scaleF32(float factor, TensorRef target, int offset, int length) {
        Tensor tensor = target.underlying();
        FloatVector scale = FloatVector.broadcast(F32_SPECIES, factor);
        int end = offset + length;
        for (int row = 0; row < target.shape().first(); row++) {
            int column = offset;
            int upperBound = offset + F32_SPECIES.loopBound(length);
            for (; column < upperBound; column += F32_SPECIES.length()) {
                long targetOffset = memoryOffset(target, row, column);
                FloatVector values = FloatVector.fromMemorySegment(F32_SPECIES, tensor.getMemorySegment(), targetOffset,
                        ByteOrder.LITTLE_ENDIAN);
                values.mul(scale).intoMemorySegment(tensor.getMemorySegment(), targetOffset, ByteOrder.LITTLE_ENDIAN);
            }
            if (column < end) {
                VectorMask<Float> mask = F32_SPECIES.indexInRange(column, end);
                long targetOffset = memoryOffset(target, row, column);
                FloatVector values = FloatVector.fromMemorySegment(F32_SPECIES, tensor.getMemorySegment(), targetOffset,
                        ByteOrder.LITTLE_ENDIAN, mask);
                values.mul(scale).intoMemorySegment(tensor.getMemorySegment(), targetOffset, ByteOrder.LITTLE_ENDIAN,
                        mask);
            }
        }
    }

    private void scaleBF16(float factor, TensorRef target, int offset, int length) {
        Tensor tensor = target.underlying();
        FloatVector scale = FloatVector.broadcast(FloatVector.SPECIES_256, factor);
        int end = offset + length;
        for (int row = 0; row < target.shape().first(); row++) {
            int column = offset;
            int upperBound = offset + FloatVector.SPECIES_256.loopBound(length);
            for (; column < upperBound; column += FloatVector.SPECIES_256.length()) {
                long targetOffset = memoryOffset(target, row, column);
                var values = ShortVector.fromMemorySegment(ShortVector.SPECIES_128, tensor.getMemorySegment(),
                                targetOffset, ByteOrder.LITTLE_ENDIAN)
                        .convertShape(VectorOperators.S2I, IntVector.SPECIES_256, 0)
                        .lanewise(VectorOperators.LSHL, BF16_BYTE_SHIFT_256)
                        .reinterpretAsFloats();
                var result = values.mul(scale)
                        .reinterpretAsInts()
                        .lanewise(VectorOperators.ASHR, BF16_BYTE_SHIFT_256)
                        .convertShape(VectorOperators.I2S, ShortVector.SPECIES_128, 0);
                ((ShortVector) result).intoMemorySegment(tensor.getMemorySegment(), targetOffset,
                        ByteOrder.LITTLE_ENDIAN);
            }
            for (; column < end; column++) {
                target.underlying().set(target.underlying().get(row, column) * factor, row, column);
            }
        }
    }

    private static long memoryOffset(TensorRef tensor, int row, int column) {
        return tensor.memorySegmentOffset(tensor.shape().getOffset(row, column));
    }
}
