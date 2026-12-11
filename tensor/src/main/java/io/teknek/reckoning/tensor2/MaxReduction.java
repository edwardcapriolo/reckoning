package io.teknek.reckoning.tensor2;

import com.google.common.base.Preconditions;
import io.teknek.reckoning.DType;

import java.util.Arrays;
import java.util.Objects;

/** Port of PyTorch's {@code input.max(dim, keepdim)} reduction for dense floating-point tensors. */
public final class MaxReduction {
    private final TensorRef source;
    private Integer dimension;
    private boolean keepDim;
    private TensorRef values;
    private TensorRef indices;

    public MaxReduction(TensorRef source) {
        this.source = Objects.requireNonNull(source, "source");
    }

    public MaxReduction dim(int dimension) {
        this.dimension = dimension;
        return this;
    }

    public MaxReduction keepDim(boolean keepDim) {
        this.keepDim = keepDim;
        return this;
    }

    public TensorRef source() {
        return source;
    }

    public int dimension() {
        return Objects.requireNonNull(dimension, "dimension");
    }

    public boolean keepDim() {
        return keepDim;
    }

    public TensorRef values() {
        return values;
    }

    public TensorRef indices() {
        return indices;
    }

    void outputs(TensorRef values, TensorRef indices) {
        this.values = values;
        this.indices = indices;
    }

    void validateSource() {
        Preconditions.checkArgument(source.dims() >= 2, "max(dim, keepdim) expects rank >= 2");
        Preconditions.checkArgument(dimension != null, "Reduction dimension must be set");
        int normalizedDimension = normalizedDimension();
        Preconditions.checkArgument(normalizedDimension == source.dims() - 1,
                "The current Lighter max provider supports reduction of the last dimension");
        Preconditions.checkArgument(source.shape().last() > 0, "Cannot reduce an empty dimension");
        Preconditions.checkArgument(keepDim || source.dims() > 2,
                "Tensor2 cannot represent a rank-1 max output when reducing rank-2 input with keepdim=false");
        Preconditions.checkArgument(source.dType() == DType.F32 || source.dType() == DType.BF16
                        || source.dType() == DType.F16,
                "Max reduction supports F32, BF16, and F16");
    }

    void validate() {
        validateSource();
        Preconditions.checkArgument(values != null, "Max values output must be set");
        Preconditions.checkArgument(indices != null, "Max indices output must be set");
        int[] expectedShape = outputShape();
        Preconditions.checkArgument(values.dims() == expectedShape.length && indices.dims() == expectedShape.length,
                "Max output ranks must match the requested keepdim setting");
        Preconditions.checkArgument(source.dType() == values.dType(),
                "Max values dtype must match input dtype");
        Preconditions.checkArgument(indices.dType() == DType.F32,
                "Max indices currently use F32 storage; Tensor2 I64 support is required for PyTorch dtype parity");
        Preconditions.checkArgument(source.device().equals(values.device())
                        && source.device().equals(indices.device()),
                "Max input and outputs must be on the same device");

        Preconditions.checkArgument(Arrays.equals(expectedShape, values.shape().shapeArray())
                        && Arrays.equals(expectedShape, indices.shape().shapeArray()),
                "Max output shapes must match the requested reduction dimensions");
    }

    int normalizedDimension() {
        int requested = dimension();
        int normalized = requested < 0 ? requested + source.dims() : requested;
        Preconditions.checkArgument(normalized >= 0 && normalized < source.dims(),
                "Max reduction dimension is out of bounds");
        return normalized;
    }

    int[] outputShape() {
        int[] inputShape = source.shape().shapeArray();
        if (keepDim) {
            inputShape[normalizedDimension()] = 1;
            return inputShape;
        }
        int[] outputShape = new int[inputShape.length - 1];
        System.arraycopy(inputShape, 0, outputShape, 0, normalizedDimension());
        System.arraycopy(inputShape, normalizedDimension() + 1, outputShape, normalizedDimension(),
                inputShape.length - normalizedDimension() - 1);
        return outputShape;
    }
}
