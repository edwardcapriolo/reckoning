package io.teknek.reckoning.tensor2;

import com.google.common.base.Preconditions;
import io.teknek.reckoning.DType;

import java.util.Arrays;
import java.util.Objects;

/** Out-of-place tensor subtraction for scores minus a retained last-axis maximum. */
public final class Subtract {
    private final TensorRef left;
    private final TensorRef right;
    private TensorRef output;

    public Subtract(TensorRef left, TensorRef right) {
        this.left = Objects.requireNonNull(left, "left");
        this.right = Objects.requireNonNull(right, "right");
    }

    public TensorRef left() {
        return left;
    }

    public TensorRef right() {
        return right;
    }

    public TensorRef output() {
        return output;
    }

    void output(TensorRef output) {
        this.output = output;
    }

    void validateInputs() {
        Preconditions.checkArgument(left.dims() >= 2 && right.dims() == left.dims(),
                "Broadcast subtraction requires matching rank >= 2 tensors");
        Preconditions.checkArgument(left.dType() == right.dType(),
                "Broadcast subtraction input dtypes must match");
        Preconditions.checkArgument(left.dType() == DType.F32 || left.dType() == DType.BF16
                        || left.dType() == DType.F16,
                "Broadcast subtraction supports F32, BF16, and F16");
        Preconditions.checkArgument(left.device().equals(right.device()),
                "Broadcast subtraction inputs must be on the same device");
        Preconditions.checkArgument(!left.shape().isSparse() && !right.shape().isSparse(),
                "Broadcast subtraction does not support sparse tensors");
        int[] expectedRightShape = left.shape().shapeArray();
        expectedRightShape[expectedRightShape.length - 1] = 1;
        Preconditions.checkArgument(Arrays.equals(expectedRightShape, right.shape().shapeArray()),
                "Right operand must have the same leading dimensions and last dimension one");
    }

    void validate() {
        validateInputs();
        Preconditions.checkArgument(output != null, "Subtraction output must be set");
        Preconditions.checkArgument(output.dType() == left.dType()
                        && output.device().equals(left.device())
                        && Arrays.equals(output.shape().shapeArray(), left.shape().shapeArray()),
                "Subtraction output must match left operand shape, dtype, and device");
    }
}
