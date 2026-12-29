package io.teknek.reckoning.tensor2;

import java.util.Objects;

/** PyTorch-compatible elementwise Softplus: log(1 + exp(beta * x)) / beta. */
public final class Softplus {
    private final TensorRef source;
    private TensorRef destination;
    private float beta = 1.0f;
    private float threshold = 20.0f;
    private Threading threading = Threading.PROVIDER;

    public Softplus(TensorRef source) {
        this.source = Objects.requireNonNull(source, "source");
    }

    public Softplus destination(TensorRef destination) {
        this.destination = Objects.requireNonNull(destination, "destination");
        return this;
    }

    public Softplus beta(float beta) {
        if (!(beta > 0.0f) || !Float.isFinite(beta)) {
            throw new IllegalArgumentException("Softplus beta must be finite and positive");
        }
        this.beta = beta;
        return this;
    }

    public Softplus threshold(float threshold) {
        if (!Float.isFinite(threshold)) {
            throw new IllegalArgumentException("Softplus threshold must be finite");
        }
        this.threshold = threshold;
        return this;
    }

    public Softplus threading(Threading threading) {
        this.threading = Objects.requireNonNull(threading, "threading");
        return this;
    }

    public TensorRef source() { return source; }
    public TensorRef destination() { return destination; }
    public float beta() { return beta; }
    public float threshold() { return threshold; }
    public Threading threading() { return threading; }
}
