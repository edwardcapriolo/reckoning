package io.teknek.reckoning.tensor2;

import com.google.common.base.Preconditions;
import io.teknek.reckoning.DType;

import java.util.Arrays;
import java.util.Objects;

/** Out-of-place elementwise tensor addition with PyTorch-style broadcasting. */
public final class Add {
    private final TensorRef left;
    private final TensorRef right;
    private TensorRef output;

    public Add(TensorRef left, TensorRef right) {
        this.left = Objects.requireNonNull(left, "left");
        this.right = Objects.requireNonNull(right, "right");
    }

    public TensorRef left() { return left; }
    public TensorRef right() { return right; }
    public TensorRef output() { return output; }

    void output(TensorRef output) { this.output = output; }

    public int[] outputShape() {
        int rank = Math.max(left.dims(), right.dims());
        int[] shape = new int[rank];
        for (int dimension = 0; dimension < rank; dimension++) {
            int leftDimension = Multiply.alignedDimension(left, rank, dimension);
            int rightDimension = Multiply.alignedDimension(right, rank, dimension);
            Preconditions.checkArgument(leftDimension == rightDimension
                            || leftDimension == 1 || rightDimension == 1,
                    "Cannot broadcast shapes %s and %s", left.shape(), right.shape());
            shape[dimension] = Math.max(leftDimension, rightDimension);
        }
        return shape;
    }

    void validateInputs() {
        Preconditions.checkArgument(left.dType() == DType.F32 && right.dType() == DType.F32,
                "Add currently supports F32 inputs");
        Preconditions.checkArgument(left.device().equals(right.device()),
                "Add inputs must be on the same device");
        Preconditions.checkArgument(!left.shape().isSparse() && !right.shape().isSparse(),
                "Add does not support sparse tensors");
        outputShape();
    }

    void validate() {
        validateInputs();
        Preconditions.checkArgument(output != null, "Add output must be set");
        Preconditions.checkArgument(output.dType() == DType.F32
                        && output.device().equals(left.device())
                        && Arrays.equals(output.shape().shapeArray(), outputShape()),
                "Add output must match the broadcast shape, F32 dtype, and device");
    }
}
