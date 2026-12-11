package io.teknek.reckoning.tensor2;

import com.google.common.base.Preconditions;
import io.teknek.reckoning.tensor.TensorShape;

import java.lang.foreign.MemorySegment;
import java.util.Objects;
import java.util.function.Function;

/**
 * Logical tensor facade for a zero-copy view. Coordinates are mapped to the parent TensorRef;
 * direct-memory providers use the view's stride metadata and mapped element offsets.
 */
final class TensorRefViewTensor extends Tensor {
    private final TensorRef source;
    private final TensorShape shape;
    private final Function<int[], int[]> sourceCoordinates;

    TensorRefViewTensor(TensorRef source, TensorShape shape, Function<int[], int[]> sourceCoordinates) {
        this.source = Objects.requireNonNull(source, "source");
        this.shape = Objects.requireNonNull(shape, "shape");
        this.sourceCoordinates = Objects.requireNonNull(sourceCoordinates, "sourceCoordinates");
    }

    private int[] map(int... coordinates) {
        Preconditions.checkArgument(coordinates.length == shape.dims(),
                "Expected %s coordinates but got %s", shape.dims(), coordinates.length);
        for (int dimension = 0; dimension < coordinates.length; dimension++) {
            Preconditions.checkArgument(coordinates[dimension] >= 0
                            && coordinates[dimension] < shape.dim(dimension),
                    "Coordinate %s is out of bounds for dimension %s", coordinates[dimension], dimension);
        }
        return sourceCoordinates.apply(coordinates);
    }

    @Override
    public float get(int... dims) {
        return source.get(map(dims));
    }

    @Override
    public float get(int row, int column) {
        Preconditions.checkArgument(shape.dims() == 2, "Tensor view is not rank 2");
        return source.get(map(row, column));
    }

    @Override
    public void set(float value, int row, int column) {
        Preconditions.checkArgument(shape.dims() == 2, "Tensor view is not rank 2");
        source.set(value, map(row, column));
    }

    @Override
    public void set(float value, int... dims) {
        source.set(value, map(dims));
    }

    @Override
    public MemorySegment getMemorySegment() {
        return source.memorySegment();
    }

    @Override
    public int getMemorySegmentOffset(int flatOffset) {
        return source.memorySegmentOffset(source.shape().getOffset(map(TensorLayouts.coordinates(shape, flatOffset))));
    }

    @Override
    long deviceHandle() {
        return source.deviceHandle();
    }
}
