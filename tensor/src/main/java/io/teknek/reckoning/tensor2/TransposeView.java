package io.teknek.reckoning.tensor2;

import java.util.Objects;

/** Describes a zero-copy view that swaps two tensor dimensions. */
public final class TransposeView {
    private TensorRef source;
    private int firstDimension = -1;
    private int secondDimension = -1;

    public TransposeView source(TensorRef source) {
        this.source = Objects.requireNonNull(source, "source");
        return this;
    }

    public TransposeView dimensions(int firstDimension, int secondDimension) {
        this.firstDimension = firstDimension;
        this.secondDimension = secondDimension;
        return this;
    }

    public TensorRef source() { return source; }
    public int firstDimension() { return firstDimension; }
    public int secondDimension() { return secondDimension; }
}
