package io.teknek.reckoning.tensor2;

import io.teknek.reckoning.tensor.TensorShape;

import java.util.Objects;

/** Describes a zero-copy reshape view of a tensor with compatible strides. */
public final class ReshapeView {
    private TensorRef source;
    private TensorShape shape;

    public ReshapeView source(TensorRef source) {
        this.source = Objects.requireNonNull(source, "source");
        return this;
    }

    public ReshapeView shape(TensorShape shape) {
        this.shape = Objects.requireNonNull(shape, "shape");
        return this;
    }

    public TensorRef source() { return source; }
    public TensorShape shape() { return shape; }
}
