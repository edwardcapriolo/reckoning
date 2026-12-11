package io.teknek.reckoning.tensor2;

import java.util.Objects;

/** The value and argmax-index tensors returned by {@code max(dim, keepdim)}. */
public record MaxReductionResult(TensorRef values, TensorRef indices) implements AutoCloseable {
    public MaxReductionResult {
        Objects.requireNonNull(values, "values");
        Objects.requireNonNull(indices, "indices");
    }

    @Override
    public void close() {
        try {
            values.close();
        } finally {
            indices.close();
        }
    }
}
