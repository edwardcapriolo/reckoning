package io.teknek.reckoning.tensor2;

import com.google.common.base.Preconditions;
import io.teknek.reckoning.DType;

import java.util.Arrays;
import java.util.Objects;

/** Out-of-place last-dimension softmax with an explicit computation dtype. */
public final class Softmax {
    private final TensorRef source;
    private Integer dimension;
    private DType computationDType;
    private TensorRef output;

    public Softmax(TensorRef source) {
        this.source = Objects.requireNonNull(source, "source");
    }

    public Softmax dim(int dimension) {
        this.dimension = dimension;
        return this;
    }

    public Softmax dtype(DType computationDType) {
        this.computationDType = computationDType;
        return this;
    }

    public TensorRef source() {
        return source;
    }

    public DType computationDType() {
        return computationDType;
    }

    public TensorRef output() {
        return output;
    }

    void output(TensorRef output) {
        this.output = output;
    }

    void validateSource() {
        Preconditions.checkArgument(source.dims() >= 2, "Softmax expects rank >= 2");
        Preconditions.checkArgument(source.shape().last() > 0, "Cannot softmax an empty last dimension");
        Preconditions.checkArgument(dimension != null, "Softmax dimension must be set");
        int normalizedDimension = normalizedDimension();
        Preconditions.checkArgument(normalizedDimension == source.dims() - 1,
                "The current softmax provider supports the last dimension");
        Preconditions.checkArgument(computationDType == DType.F32,
                "PyTorch-compatible attention softmax computes in F32");
        Preconditions.checkArgument(source.dType() == DType.F32 || source.dType() == DType.BF16
                        || source.dType() == DType.F16,
                "Softmax supports F32, BF16, and F16 inputs");
    }

    void validate() {
        validateSource();
        Preconditions.checkArgument(output != null, "Softmax output must be set");
        Preconditions.checkArgument(output.dType() == DType.F32
                        && output.device().equals(source.device())
                        && Arrays.equals(output.shape().shapeArray(), source.shape().shapeArray()),
                "F32 softmax output must match input shape and device");
    }

    int normalizedDimension() {
        int requested = dimension;
        int normalized = requested < 0 ? requested + source.dims() : requested;
        Preconditions.checkArgument(normalized >= 0 && normalized < source.dims(),
                "Softmax dimension is out of bounds");
        return normalized;
    }
}
