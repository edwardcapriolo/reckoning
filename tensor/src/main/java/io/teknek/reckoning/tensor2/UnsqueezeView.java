package io.teknek.reckoning.tensor2;

import java.util.Objects;

/** Describes a zero-copy view with a singleton dimension inserted at dimension zero. */
public final class UnsqueezeView {
    private TensorRef source;
    private int dimension = Integer.MIN_VALUE;

    public UnsqueezeView source(TensorRef source) {
        this.source = Objects.requireNonNull(source, "source");
        return this;
    }

    public UnsqueezeView dimension(int dimension) {
        this.dimension = dimension;
        return this;
    }

    public TensorRef source() { return source; }
    public int dimension() { return dimension; }
}
