package io.teknek.reckoning.tensor2;

import com.google.common.base.Preconditions;
import io.teknek.reckoning.tensor.TensorShape;

import java.util.Arrays;

/** Shape/stride helpers shared by zero-copy TensorRef views. */
final class TensorLayouts {
    private TensorLayouts() {
    }

    static int[] contiguousStrides(TensorShape shape) {
        int[] dimensions = shape.shapeArray();
        int[] strides = new int[dimensions.length];
        long stride = 1;
        for (int dimension = dimensions.length - 1; dimension >= 0; dimension--) {
            strides[dimension] = Math.toIntExact(stride);
            stride = Math.multiplyExact(stride, dimensions[dimension]);
        }
        return strides;
    }

    static int[] strides(TensorShape shape, int rowStride) {
        int[] strides = contiguousStrides(shape);
        if (shape.dims() == 2 && rowStride > 0) {
            strides[0] = rowStride;
        }
        return strides;
    }

    /**
     * Computes PyTorch-style view strides. A reshape is valid only when each old contiguous
     * subspace can be split/merged without changing the address order.
     */
    static int[] reshapeStrides(TensorShape oldShape, int[] oldStrides, TensorShape newShape) {
        Preconditions.checkArgument(!oldShape.isSparse() && !newShape.isSparse(),
                "Cannot reshape a sparse tensor as a view");
        Preconditions.checkArgument(oldShape.size() == newShape.size(),
                "Reshape view must preserve the number of elements");
        int[] oldDimensions = oldShape.shapeArray();
        int[] newDimensions = newShape.shapeArray();
        Preconditions.checkArgument(oldStrides.length == oldDimensions.length,
                "Source stride rank does not match shape rank");
        if (oldShape.size() == 0) {
            return contiguousStrides(newShape);
        }

        int[] newStrides = new int[newDimensions.length];
        int viewDimension = newDimensions.length - 1;
        long tensorElements = 1;
        long viewElements = 1;
        long chunkBaseStride = oldStrides[oldStrides.length - 1];

        for (int tensorDimension = oldDimensions.length - 1; tensorDimension >= 0; tensorDimension--) {
            tensorElements = Math.multiplyExact(tensorElements, oldDimensions[tensorDimension]);
            boolean endOfChunk = tensorDimension == 0
                    || (oldDimensions[tensorDimension - 1] != 1
                    && oldStrides[tensorDimension - 1]
                    != Math.multiplyExact(tensorElements, chunkBaseStride));
            if (!endOfChunk) {
                continue;
            }

            while (viewDimension >= 0
                    && (viewElements < tensorElements || newDimensions[viewDimension] == 1)) {
                newStrides[viewDimension] = Math.toIntExact(Math.multiplyExact(viewElements, chunkBaseStride));
                viewElements = Math.multiplyExact(viewElements, newDimensions[viewDimension]);
                viewDimension--;
            }
            Preconditions.checkArgument(viewElements == tensorElements,
                    "Requested shape is incompatible with source strides %s -> %s",
                    Arrays.toString(oldStrides), Arrays.toString(newDimensions));

            if (tensorDimension > 0) {
                chunkBaseStride = oldStrides[tensorDimension - 1];
                tensorElements = 1;
                viewElements = 1;
            }
        }
        Preconditions.checkArgument(viewDimension == -1,
                "Requested shape is incompatible with source strides %s -> %s",
                Arrays.toString(oldStrides), Arrays.toString(newDimensions));
        return newStrides;
    }

    static int[] coordinates(TensorShape shape, int flatOffset) {
        Preconditions.checkArgument(flatOffset >= 0 && flatOffset < shape.size(),
                "Flat tensor offset is out of bounds");
        int[] coordinates = new int[shape.dims()];
        int remaining = flatOffset;
        for (int dimension = shape.dims() - 1; dimension >= 0; dimension--) {
            int size = shape.dim(dimension);
            coordinates[dimension] = remaining % size;
            remaining /= size;
        }
        return coordinates;
    }

    static boolean isContiguous(TensorShape shape, int[] strides) {
        if (shape.isSparse() || strides.length != shape.dims()) {
            return false;
        }
        int[] expected = contiguousStrides(shape);
        for (int dimension = 0; dimension < expected.length; dimension++) {
            if (shape.dim(dimension) > 1 && strides[dimension] != expected[dimension]) {
                return false;
            }
        }
        return true;
    }

    static boolean supportsRowMajorKernel(TensorRef tensor) {
        return tensor != null && tensor.dims() == 2 && !tensor.shape().isSparse()
                && tensor.isLastDimensionContiguous()
                && ((tensor.dType() != io.teknek.reckoning.DType.Q4
                        && tensor.dType() != io.teknek.reckoning.DType.I8)
                        || tensor.hasCanonicalQuantizedLayout());
    }

    static boolean supportsCpuRowMajorKernel(TensorRef tensor) {
        return supportsRowMajorKernel(tensor) && "cpu".equals(tensor.device());
    }
}
