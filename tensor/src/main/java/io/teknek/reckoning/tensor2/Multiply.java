package io.teknek.reckoning.tensor2;

import com.google.common.base.Preconditions;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;

import java.util.Arrays;
import java.util.Objects;

/** Out-of-place elementwise tensor multiplication with PyTorch-style broadcasting. */
public final class Multiply {
    private final TensorRef left;
    private final TensorRef right;
    private TensorRef output;
    private BroadcastMultiplyStrategy strategy = BroadcastMultiplyStrategy.OFFSET;

    public Multiply(TensorRef left, TensorRef right) {
        this.left = Objects.requireNonNull(left, "left");
        this.right = Objects.requireNonNull(right, "right");
    }

    public TensorRef left() { return left; }
    public TensorRef right() { return right; }
    public TensorRef output() { return output; }

    void output(TensorRef output) { this.output = output; }
    BroadcastMultiplyStrategy strategy() { return strategy; }
    void strategy(BroadcastMultiplyStrategy strategy) { this.strategy = strategy; }

    public int[] outputShape() {
        int rank = Math.max(left.dims(), right.dims());
        int[] shape = new int[rank];
        for (int dimension = 0; dimension < rank; dimension++) {
            int leftDimension = alignedDimension(left, rank, dimension);
            int rightDimension = alignedDimension(right, rank, dimension);
            Preconditions.checkArgument(leftDimension == rightDimension
                            || leftDimension == 1 || rightDimension == 1,
                    "Cannot broadcast shapes %s and %s", left.shape(), right.shape());
            shape[dimension] = Math.max(leftDimension, rightDimension);
        }
        return shape;
    }

    void validateInputs() {
        Preconditions.checkArgument(left.dType() == DType.F32 && right.dType() == DType.F32,
                "Multiply currently supports F32 inputs");
        Preconditions.checkArgument(left.device().equals(right.device()),
                "Multiply inputs must be on the same device");
        Preconditions.checkArgument(!left.shape().isSparse() && !right.shape().isSparse(),
                "Multiply does not support sparse tensors");
        outputShape();
    }

    void validate() {
        validateInputs();
        Preconditions.checkArgument(output != null, "Multiply output must be set");
        Preconditions.checkArgument(output.dType() == DType.F32
                        && output.device().equals(left.device())
                        && Arrays.equals(output.shape().shapeArray(), outputShape()),
                "Multiply output must match the broadcast shape, F32 dtype, and device");
    }

    static int alignedDimension(TensorRef tensor, int rank, int dimension) {
        int sourceDimension = dimension - (rank - tensor.dims());
        return sourceDimension < 0 ? 1 : tensor.shape().dim(sourceDimension);
    }
}
