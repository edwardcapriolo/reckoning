package io.teknek.reckoning.tensor2;

public class Scale {
    private final float factor;
    private TensorRef target;
    private int offset;
    private int length;
    private Threading threading = Threading.PROVIDER;

    public Scale(float factor) {
        this.factor = factor;
    }

    public Scale target(TensorRef target) {
        this.target = target;
        return this;
    }

    public Scale offsetAndLength(int offset, int length) {
        this.offset = offset;
        this.length = length;
        return this;
    }

    public Scale threading(Threading threading) {
        this.threading = java.util.Objects.requireNonNull(threading, "threading");
        return this;
    }

    public float getFactor() {
        return factor;
    }

    public TensorRef getTarget() {
        return target;
    }

    public int getOffset() {
        return offset;
    }

    public int getLength() {
        return length;
    }

    public Threading getThreading() { return threading; }
}
