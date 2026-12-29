package io.teknek.reckoning.tensor2;

import com.google.common.base.Preconditions;
import io.teknek.reckoning.DType;
import io.teknek.dysfx.Either;

import java.util.Arrays;

class NaiveOps implements TensorOps {

    @Override
    public Either<OpSupport, Void> conv1d(Conv1D operation) {
        operation.validate();
        TensorRef input = operation.input();
        TensorRef weight = operation.weight();
        TensorRef output = operation.output();
        if (!"cpu".equals(input.device()) || input.dType() != DType.F32
                || weight.dType() != DType.F32 || output.dType() != DType.F32) {
            return Either.Left(OpSupport.Unsupported);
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
        for (int b = 0; b < batch; b++) {
            for (int outputChannel = 0; outputChannel < outputChannels; outputChannel++) {
                int group = outputChannel / outputChannelsPerGroup;
                for (int outputTime = 0; outputTime < outputLength; outputTime++) {
                    float sum = bias == null ? 0.0f : bias.get(0, outputChannel);
                    int inputStart = outputTime * operation.stride() - operation.padding();
                    for (int inputChannel = 0; inputChannel < inputChannelsPerGroup; inputChannel++) {
                        int sourceChannel = group * inputChannelsPerGroup + inputChannel;
                        for (int kernelIndex = 0; kernelIndex < kernel; kernelIndex++) {
                            int sourceTime = inputStart + kernelIndex * operation.dilation();
                            if (sourceTime >= 0 && sourceTime < inputLength) {
                                sum += input.get(b, sourceChannel, sourceTime)
                                        * weight.get(outputChannel, inputChannel, kernelIndex);
                            }
                        }
                    }
                    output.set(sum, b, outputChannel, outputTime);
                }
            }
        }
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> sigmoid(TensorRef target) {
        for (int row = 0; row < target.shape().first(); row++) {
            for (int column = 0; column < target.shape().last(); column++) {
                target.set((float) (1.0 / (1.0 + Math.exp(-target.get(row, column)))), row, column);
            }
        }
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> softplus(Softplus operation) {
        TensorRef input = operation.source();
        TensorRef output = operation.destination();
        if (input.dType() != DType.F32 || output.dType() != DType.F32
                || !input.shape().equals(output.shape())) {
            return Either.Left(OpSupport.Unsupported);
        }
        int[] coordinates = new int[input.dims()];
        for (int index = 0; index < input.size(); index++) {
            int remaining = index;
            for (int dimension = input.dims() - 1; dimension >= 0; dimension--) {
                coordinates[dimension] = remaining % input.shape().dim(dimension);
                remaining /= input.shape().dim(dimension);
            }
            float value = input.get(coordinates);
            double scaled = operation.beta() * value;
            output.set(scaled > operation.threshold()
                            ? value
                            : (float) (Math.log1p(Math.exp(scaled)) / operation.beta()),
                    coordinates);
        }
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> headwiseMultiply(HeadwiseMultiply operation) {
        TensorRef target = operation.target();
        TensorRef gates = operation.gates();
        for (int row = 0; row < target.shape().first(); row++) {
            for (int head = 0; head < operation.heads(); head++) {
                float gate = gates.get(row, head);
                int offset = head * operation.headSize();
                for (int column = 0; column < operation.headSize(); column++) {
                    target.set(target.get(row, offset + column) * gate, row, offset + column);
                }
            }
        }
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> sum(TensorRef input, int row, int offset, int length, TensorRef output) {
        Preconditions.checkArgument(input.dims() == 2, "sum expects a 2D input");
        Preconditions.checkArgument(output.shape().first() == 1 && output.shape().last() == 1,
                "sum output must have shape [1, 1]");
        Preconditions.checkArgument(output.dType() == DType.F32, "sum output must be F32");
        Preconditions.checkArgument(row >= 0 && row < input.shape().first(), "sum row out of bounds");
        Preconditions.checkArgument(offset >= 0 && length > 0 && offset + length <= input.shape().last(),
                "sum window out of bounds");
        float sum = 0.0f;
        for (int column = offset; column < offset + length; column++) {
            sum += input.get(row, column);
        }
        output.set(sum, 0, 0);
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> exp(TensorRef input, TensorRef output, int offset, int length) {
        Preconditions.checkArgument(input.shape().equals(output.shape()), "Input and output shapes must match");
        Preconditions.checkArgument(offset >= 0 && length >= 0 && offset + length <= input.shape().last(),
                "exp window out of bounds");
        for (int row = 0; row < input.shape().first(); row++) {
            for (int column = offset; column < offset + length; column++) {
                output.set((float) net.jafama.FastMath.exp(input.get(row, column)), row, column);
            }
        }
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> neg(TensorRef input, TensorRef output) {
        Preconditions.checkArgument(input.dims() == 2 && output.dims() == 2,
                "neg expects 2D tensors");
        Preconditions.checkArgument(input.shape().equals(output.shape()),
                "Input and output shapes must match");
        Preconditions.checkArgument(input.dType() == output.dType(),
                "Input and output dtypes must match");
        Preconditions.checkArgument(input.dType() == DType.F32 || input.dType() == DType.BF16,
                "neg supports F32 and BF16 tensors");
        for (int row = 0; row < input.shape().first(); row++) {
            for (int column = 0; column < input.shape().last(); column++) {
                output.set(-input.get(row, column), row, column);
            }
        }
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> max(TensorRef input, int row, int offset, int length, TensorRef output) {
        Preconditions.checkArgument(input.dims() == 2, "max expects a 2D input");
        Preconditions.checkArgument(output.shape().first() == 1 && output.shape().last() == 1,
                "max output must have shape [1, 1]");
        Preconditions.checkArgument(output.dType() == DType.F32, "max output must be F32");
        Preconditions.checkArgument(row >= 0 && row < input.shape().first(), "max row out of bounds");
        Preconditions.checkArgument(offset >= 0 && length > 0 && offset + length <= input.shape().last(),
                "max window out of bounds");
        float maximum = input.get(row, offset);
        for (int column = offset + 1; column < offset + length; column++) {
            maximum = Math.max(maximum, input.get(row, column));
        }
        output.set(maximum, 0, 0);
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> maxReduction(MaxReduction operation) {
        TensorRef input = operation.source();
        TensorRef values = operation.values();
        TensorRef indices = operation.indices();
        operation.validate();
        if (!"cpu".equals(input.device()) || input.shape().isSparse()
                || values.shape().isSparse() || indices.shape().isSparse()) {
            return Either.Left(OpSupport.Unsupported);
        }

        int columns = input.shape().last();
        int rows = Math.toIntExact(input.size() / columns);
        int lastDimension = input.dims() - 1;
        for (int row = 0; row < rows; row++) {
            int[] inputCoordinates = TensorLayouts.coordinates(input.shape(), row * columns);
            float maximum = input.get(inputCoordinates);
            int maximumIndex = 0;
            for (int column = 1; column < columns; column++) {
                inputCoordinates[lastDimension] = column;
                float value = input.get(inputCoordinates);
                if (Float.isNaN(value)) {
                    if (!Float.isNaN(maximum)) {
                        maximum = value;
                        maximumIndex = column;
                    }
                } else if (!Float.isNaN(maximum) && value > maximum) {
                    maximum = value;
                    maximumIndex = column;
                }
            }
            int[] outputCoordinates = TensorLayouts.coordinates(values.shape(), row);
            values.set(maximum, outputCoordinates);
            indices.set(maximumIndex, TensorLayouts.coordinates(indices.shape(), row));
        }
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> subtract(Subtract operation) {
        operation.validate();
        TensorRef left = operation.left();
        TensorRef right = operation.right();
        TensorRef output = operation.output();
        if (!"cpu".equals(left.device()) || left.shape().isSparse() || right.shape().isSparse()
                || output.shape().isSparse()) {
            return Either.Left(OpSupport.Unsupported);
        }
        int columns = left.shape().last();
        int rows = Math.toIntExact(left.size() / columns);
        int lastDimension = left.dims() - 1;
        for (int row = 0; row < rows; row++) {
            int[] leftCoordinates = TensorLayouts.coordinates(left.shape(), row * columns);
            int[] rightCoordinates = Arrays.copyOf(leftCoordinates, leftCoordinates.length);
            rightCoordinates[lastDimension] = 0;
            float rowMaximum = right.get(rightCoordinates);
            for (int column = 0; column < columns; column++) {
                leftCoordinates[lastDimension] = column;
                output.set(left.get(leftCoordinates) - rowMaximum, leftCoordinates);
            }
        }
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> softmax(Softmax operation) {
        operation.validate();
        TensorRef input = operation.source();
        TensorRef output = operation.output();
        if (!"cpu".equals(input.device()) || input.shape().isSparse() || output.shape().isSparse()) {
            return Either.Left(OpSupport.Unsupported);
        }
        int columns = input.shape().last();
        int rows = Math.toIntExact(input.size() / columns);
        for (int row = 0; row < rows; row++) {
            int[] coordinates = TensorLayouts.coordinates(input.shape(), row * columns);
            float maximum = input.get(coordinates);
            for (int column = 1; column < columns; column++) {
                coordinates[coordinates.length - 1] = column;
                maximum = Math.max(maximum, input.get(coordinates));
            }
            float sum = 0.0f;
            for (int column = 0; column < columns; column++) {
                coordinates[coordinates.length - 1] = column;
                float exponential = (float) Math.exp(input.get(coordinates) - maximum);
                output.set(exponential, coordinates);
                sum += exponential;
            }
            for (int column = 0; column < columns; column++) {
                coordinates[coordinates.length - 1] = column;
                output.set(output.get(coordinates) / sum, coordinates);
            }
        }
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> argMax(TensorRef input, TensorRef output, int offset, int length) {
        Preconditions.checkArgument(input.shape().first() == 1, "argMax expects one row");
        Preconditions.checkArgument(output.shape().first() == 1 && output.shape().last() == 2,
                "argMax output must have shape [1, 2]");
        Preconditions.checkArgument(output.dType() == DType.F32, "argMax output must be F32");
        Preconditions.checkArgument(offset >= 0 && length > 0 && offset + length <= input.shape().last(),
                "argMax window out of bounds");
        int maxIndex = offset;
        float maxValue = input.get(0, offset);
        for (int column = offset + 1; column < offset + length; column++) {
            float value = input.get(0, column);
            if (value > maxValue) {
                maxIndex = column;
                maxValue = value;
            }
        }
        output.set(maxIndex, 0, 0);
        output.set(maxValue, 0, 1);
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> accumulate(TensorRef a, TensorRef b, int offset, int length) {
        Preconditions.checkArgument(a.dims() == b.dims());
        Preconditions.checkArgument(a.shape().last() == b.shape().last());
        Preconditions.checkArgument(b.shape().first() == 1 || a.shape().first() == b.shape().first());
        Preconditions.checkArgument(offset >= 0 && length >= 0 && offset + length <= a.shape().last());
        boolean broadcast = b.shape().first() == 1;
        for (int row = 0; row < a.shape().first(); row++) {
            int sourceRow = broadcast ? 0 : row;
            for (int column = offset; column < offset + length; column++) {
                a.set(a.get(row, column) + b.get(sourceRow, column), row, column);
            }
        }
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> multiplyAccumulate(TensorRef a, TensorRef b, int offset, int length) {
        Preconditions.checkArgument(a.dims() == b.dims());
        Preconditions.checkArgument(a.shape().last() == b.shape().last());
        Preconditions.checkArgument(b.shape().first() == 1 || a.shape().first() == b.shape().first());
        Preconditions.checkArgument(offset >= 0 && length >= 0 && offset + length <= a.shape().last());

        boolean isBatch = b.shape().first() > 1;
        for (int ai = 0; ai < a.shape().first(); ai++) {
            int bi = isBatch ? ai : 0;
            for (int i = offset; i < offset + length; ++i) {
                a.underlying().set(a.underlying().get(ai, i) * b.underlying().get(bi, i), ai, i);
            }
        }
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> multiply(Multiply operation) {
        operation.validate();
        TensorRef left = operation.left();
        TensorRef right = operation.right();
        TensorRef output = operation.output();
        int rank = output.dims();
        int[] outputCoordinates = new int[rank];
        int[] leftCoordinates = new int[left.dims()];
        int[] rightCoordinates = new int[right.dims()];
        for (int flat = 0; flat < output.shape().size(); flat++) {
            outputCoordinates = TensorLayouts.coordinates(output.shape(), flat);
            mapBroadcastCoordinates(outputCoordinates, left, leftCoordinates);
            mapBroadcastCoordinates(outputCoordinates, right, rightCoordinates);
            output.set(left.get(leftCoordinates) * right.get(rightCoordinates), outputCoordinates);
        }
        return Either.Right(null);
    }

    private static void mapBroadcastCoordinates(int[] outputCoordinates, TensorRef input,
            int[] inputCoordinates) {
        int rankOffset = outputCoordinates.length - input.dims();
        for (int dimension = 0; dimension < input.dims(); dimension++) {
            int outputCoordinate = outputCoordinates[rankOffset + dimension];
            inputCoordinates[dimension] = input.shape().dim(dimension) == 1 ? 0 : outputCoordinate;
        }
    }

    @Override
    public Either<OpSupport, Void> add(Add operation) {
        operation.validate();
        TensorRef left = operation.left();
        TensorRef right = operation.right();
        TensorRef output = operation.output();
        int[] outputCoordinates;
        int[] leftCoordinates = new int[left.dims()];
        int[] rightCoordinates = new int[right.dims()];
        for (int flat = 0; flat < output.shape().size(); flat++) {
            outputCoordinates = TensorLayouts.coordinates(output.shape(), flat);
            mapBroadcastCoordinates(outputCoordinates, left, leftCoordinates);
            mapBroadcastCoordinates(outputCoordinates, right, rightCoordinates);
            output.set(left.get(leftCoordinates) + right.get(rightCoordinates), outputCoordinates);
        }
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> reshape(TensorRef input, TensorRef output) {
        Preconditions.checkArgument(input.dims() == 2 && output.dims() == 2, "Reshape requires 2D tensors");
        Preconditions.checkArgument(input.shape().equals(output.shape()), "Input and output shapes must match");
        if (output.dType() == DType.Q4) {
            reshapeQ4(input, output);
            return Either.Right(null);
        }
        if (output.dType() == DType.I8) {
            reshapeI8(input, output);
            return Either.Right(null);
        }
        if (output.dType() == DType.F16 || output.dType() == DType.F32 || output.dType() == DType.BF16) {
            for (int row = 0; row < input.shape().first(); row++) {
                for (int column = 0; column < input.shape().last(); column++) {
                    output.underlying().set(input.underlying().get(row, column), row, column);
                }
            }
            return Either.Right(null);
        }
        return Either.Left(OpSupport.Unsupported);
    }

    @Override
    public Either<OpSupport, Void> gatherRowsScale(TensorRef output, TensorRef embeddings,
            int[] inputIds, float scale) {
        Preconditions.checkArgument(output.dims() == 2 && embeddings.dims() == 2,
                "gatherRowsScale requires 2D tensors");
        Preconditions.checkArgument(output.shape().first() == inputIds.length
                && output.shape().last() == embeddings.shape().last(), "gather shape mismatch");
        for (int row = 0; row < inputIds.length; row++) {
            int token = inputIds[row];
            Preconditions.checkArgument(token >= 0 && token < embeddings.shape().first(), "input id out of bounds");
            for (int column = 0; column < embeddings.shape().last(); column++) {
                output.set(embeddings.get(token, column) * scale, row, column);
            }
        }
        return Either.Right(null);
    }

    private void reshapeI8(TensorRef input, TensorRef output) {
        TensorRef scale = Q8Layout.scale(output);
        Preconditions.checkArgument(scale != null, "I8 output must have scale sidecar");
        I8Tensor outputTensor = (I8Tensor) output.underlying();
        for (int row = 0; row < input.shape().first(); row++) {
            for (int column = 0; column < input.shape().last(); column += Q8Layout.BLOCK_SIZE) {
                float max = 0.0f;
                for (int i = 0; i < Q8Layout.BLOCK_SIZE; i++) {
                    float value = input.underlying().get(row, column + i);
                    float abs = Math.abs(value);
                    if (abs > max) {
                        max = abs;
                    }
                }
                float factor = max / Byte.MAX_VALUE;
                float inverse = factor != 0.0f ? 1.0f / factor : 0.0f;
                scale.underlying().set(factor, row, Q8Layout.scaleColumn(column));
                for (int i = 0; i < Q8Layout.BLOCK_SIZE; i++) {
                    outputTensor.setRawByte((byte) Math.round(input.underlying().get(row, column + i) * inverse),
                            row, column + i);
                }
            }
        }
    }

    private void reshapeQ4(TensorRef input, TensorRef output) {
        TensorRef scale = Q4Layout.scale(output);
        Preconditions.checkArgument(scale != null, "Q4 output must have scale sidecar");
        Q4Tensor outputTensor = (Q4Tensor) output.underlying();
        for (int row = 0; row < input.shape().first(); row++) {
            for (int column = 0; column < input.shape().last(); column += Q4Layout.BLOCK_SIZE) {
                float max = 0.0f;
                for (int i = 0; i < Q4Layout.BLOCK_SIZE; i++) {
                    float value = input.underlying().get(row, column + i);
                    float abs = Math.abs(value);
                    if (abs > Math.abs(max)) {
                        max = value;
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

    private int q4Nibble(float value) {
        return Math.max(0, Math.min(15, (int) (value + 8.5f)));
    }

    @Override
    public Either<OpSupport, Void> batchDotProduct(BatchDotProduct operation) {
        TensorRef result = operation.result();
        TensorRef a = operation.a();
        TensorRef b = operation.b();
        if (result.dType() != DType.F32
                && !(result.dType() == DType.BF16 && a.dType() == DType.BF16 && b.dType() == DType.BF16)) {
            return Either.Left(OpSupport.Unsupported);
        }
        Preconditions.checkArgument(result.dims() == 2 && a.dims() == 2 && b.dims() == 2);
        int bEnd = operation.bRowOffset() + operation.rowChunkSize();
        for (int resultRow = 0; resultRow < result.shape().first(); resultRow++) {
            int aRow = operation.aRowOffset() + resultRow;
            for (int bRow = operation.bRowOffset(); bRow < bEnd; bRow++) {
                float sum = 0.0f;
                for (int k = 0; k < operation.columnLength(); k++) {
                    sum += a.underlying().get(aRow, operation.aColumnOffset() + k)
                            * b.underlying().get(bRow, operation.bColumnOffset() + k);
                }
                result.underlying().set(sum, resultRow, bRow + operation.resultRowOffset());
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
        if (output.dType() != DType.F32 && output.dType() != DType.BF16) {
            return Either.Left(OpSupport.Unsupported);
        }
        for (int inputRow = 0; inputRow < input.shape().first(); inputRow++) {
            for (int row = 0; row < weightRowCount; row++) {
                float sum = 0.0f;
                int weightRow = weightRowStart + row;
                for (int column = 0; column < columnLength; column++) {
                    sum += input.underlying().get(inputRow, inputColumnStart + column)
                            * weights.underlying().get(weightRow, weightColumnStart + column);
                }
                output.underlying().set(sum, inputRow, outputColumnStart + row);
            }
        }
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> scale(float factor, TensorRef target, int offset, int length) {
        Preconditions.checkArgument(offset >= 0 && length >= 0 && offset + length <= target.shape().last());
        for (int row = 0; row < target.shape().first(); row++) {
            for (int column = offset; column < offset + length; column++) {
                target.underlying().set(target.underlying().get(row, column) * factor, row, column);
            }
        }
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> multiplyAll(float factor, TensorRef target) {
        Preconditions.checkArgument(target.dims() == 2, "multiplyAll expects a 2D tensor");
        for (int row = 0; row < target.shape().first(); row++) {
            for (int column = 0; column < target.shape().last(); column++) {
                target.underlying().set(target.underlying().get(row, column) * factor, row, column);
            }
        }
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> saxpy(float alpha, TensorRef x, TensorRef y, int xOffset, int yOffset,
            int length) {
        for (int column = 0; column < length; column++) {
            y.underlying().set(y.underlying().get(0, yOffset + column)
                    + alpha * x.underlying().get(0, xOffset + column), 0, yOffset + column);
        }
        return Either.Right(null);
    }

    @Override
    public Either<OpSupport, Void> saxpy(TensorRef alpha, TensorRef x, TensorRef y, int xOffset, int yOffset,
            int length, int alphaOffset, int xRowOffset, int batchSize) {
        for (int row = 0; row < batchSize; row++) {
            float factor = alpha.underlying().get(0, alphaOffset + row);
            for (int column = 0; column < length; column++) {
                y.underlying().set(y.underlying().get(0, yOffset + column)
                        + factor * x.underlying().get(xRowOffset + row, xOffset + column), 0, yOffset + column);
            }
        }
        return Either.Right(null);
    }
}
