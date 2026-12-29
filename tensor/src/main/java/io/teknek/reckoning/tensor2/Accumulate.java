package io.teknek.reckoning.tensor2;

public class Accumulate {
    private final TensorRef source;
    private TensorRef destination;
    private int offset;
    private int length;
    private Threading threading = Threading.PROVIDER;

    public Accumulate(TensorRef source) {
        this.source = source;
    }

    public Accumulate into(TensorRef destination) {
        this.destination = destination;
        return this;
    }

    public Accumulate offsetAndLength(int offset, int length) {
        this.offset = offset;
        this.length = length;
        return this;
    }

    public Accumulate threading(Threading threading) {
        this.threading = java.util.Objects.requireNonNull(threading, "threading");
        return this;
    }

    public TensorRef getSource() { return source; }
    public TensorRef getDestination() { return destination; }
    public int getOffset() { return offset; }
    public int getLength() { return length; }
    public Threading getThreading() { return threading; }
}
