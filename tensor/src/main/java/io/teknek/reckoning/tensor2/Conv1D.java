package io.teknek.reckoning.tensor2;

import com.google.common.base.Preconditions;
import io.teknek.reckoning.tensor.TensorShape;

import java.util.Optional;

/** Describes a batched one-dimensional cross-correlation operation. */
public final class Conv1D {
    private TensorRef input;
    private TensorRef weight;
    private TensorRef bias;
    private TensorRef output;
    private int stride = 1;
    private int padding;
    private int dilation = 1;
    private int groups = 1;
    private TensorRef packedWeight;
    private TensorRef patchWorkspace;
    private TensorRef gemmWorkspace;

    public Conv1D input(TensorRef input) {
        this.input = input;
        return this;
    }

    public Conv1D weight(TensorRef weight) {
        this.weight = weight;
        return this;
    }

    public Conv1D bias(TensorRef bias) {
        this.bias = bias;
        return this;
    }

    public Conv1D output(TensorRef output) {
        this.output = output;
        return this;
    }

    public Conv1D stride(int stride) {
        this.stride = stride;
        return this;
    }

    public Conv1D padding(int padding) {
        this.padding = padding;
        return this;
    }

    public Conv1D dilation(int dilation) {
        this.dilation = dilation;
        return this;
    }

    public Conv1D groups(int groups) {
        this.groups = groups;
        return this;
    }

    /** Supplies a persistent [out_channels, in_channels * kernel] weight layout. */
    public Conv1D packedWeight(TensorRef packedWeight) {
        this.packedWeight = packedWeight;
        return this;
    }

    /** Supplies a reusable im2col workspace for the dense F32 provider path. */
    public Conv1D patchWorkspace(TensorRef patchWorkspace) {
        this.patchWorkspace = patchWorkspace;
        return this;
    }

    /** Supplies a reusable GEMM output workspace for the dense F32 provider path. */
    public Conv1D gemmWorkspace(TensorRef gemmWorkspace) {
        this.gemmWorkspace = gemmWorkspace;
        return this;
    }

    public TensorRef input() {
        return input;
    }

    public TensorRef weight() {
        return weight;
    }

    public Optional<TensorRef> bias() {
        return Optional.ofNullable(bias);
    }

    public TensorRef output() {
        return output;
    }

    public int stride() {
        return stride;
    }

    public int padding() {
        return padding;
    }

    public int dilation() {
        return dilation;
    }

    public int groups() {
        return groups;
    }

    public Optional<TensorRef> packedWeight() {
        return Optional.ofNullable(packedWeight);
    }

    public Optional<TensorRef> patchWorkspace() {
        return Optional.ofNullable(patchWorkspace);
    }

    public Optional<TensorRef> gemmWorkspace() {
        return Optional.ofNullable(gemmWorkspace);
    }

    public TensorShape outputShape() {
        validateInputs();
        int inputLength = input.shape().dim(2);
        int kernel = weight.shape().dim(2);
        int outputLength = (inputLength + 2 * padding - dilation * (kernel - 1) - 1) / stride + 1;
        Preconditions.checkArgument(outputLength >= 1, "Conv1D output length must be positive");
        return TensorShape.of(input.shape().dim(0), weight.shape().dim(0), outputLength);
    }

    public void validate() {
        validateInputs();
        TensorShape expected = outputShape();
        if (output != null) {
            Preconditions.checkArgument(output.shape().equals(expected),
                    "Conv1D output shape %s does not match expected %s", output.shape(), expected);
            Preconditions.checkArgument(output.dType() == input.dType(), "Conv1D input/output dtypes must match");
        }
    }

    private void validateInputs() {
        Preconditions.checkArgument(input != null, "Conv1D input must be set");
        Preconditions.checkArgument(weight != null, "Conv1D weight must be set");
        Preconditions.checkArgument(input.dims() == 3, "Conv1D input must have shape [batch, channels, time]");
        Preconditions.checkArgument(weight.dims() == 3,
                "Conv1D weight must have shape [out_channels, in_channels/groups, kernel]");
        Preconditions.checkArgument(stride > 0, "Conv1D stride must be positive");
        Preconditions.checkArgument(padding >= 0, "Conv1D padding must be non-negative");
        Preconditions.checkArgument(dilation > 0, "Conv1D dilation must be positive");
        Preconditions.checkArgument(groups > 0, "Conv1D groups must be positive");
        int inputChannels = input.shape().dim(1);
        int outputChannels = weight.shape().dim(0);
        Preconditions.checkArgument(inputChannels % groups == 0,
                "Conv1D input channels must be divisible by groups");
        Preconditions.checkArgument(outputChannels % groups == 0,
                "Conv1D output channels must be divisible by groups");
        Preconditions.checkArgument(weight.shape().dim(1) == inputChannels / groups,
                "Conv1D weight input-channel dimension is invalid");
        if (bias != null) {
            // TensorRef represents vectors as [1, length], so this is the Java storage equivalent
            // of PyTorch's rank-1 bias tensor [out_channels].
            Preconditions.checkArgument(bias.dims() == 2 && bias.shape().first() == 1
                            && bias.shape().last() == outputChannels,
                    "Conv1D bias must have shape [1, %s], found %s", outputChannels, bias.shape());
        }
        if (packedWeight != null) {
            Preconditions.checkArgument(packedWeight.dims() == 2
                            && packedWeight.shape().first() == outputChannels
                            && packedWeight.shape().last() == weight.shape().dim(1) * weight.shape().dim(2),
                    "Conv1D packed weight shape is invalid: %s", packedWeight.shape());
            Preconditions.checkArgument(packedWeight.dType() == input.dType(),
                    "Conv1D packed weight dtype must match input dtype");
        }
        Preconditions.checkArgument(input.dType() == weight.dType(), "Conv1D input/weight dtypes must match");
        Preconditions.checkArgument(bias == null || bias.dType() == input.dType(),
                "Conv1D bias dtype must match input dtype");
    }
}
