package io.teknek.reckoning.generator2;

import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.tensor2.BatchDotProduct;
import io.teknek.reckoning.tensor2.TensorRef;

import java.util.Objects;

/** Provider-backed bias-free linear projection used by model ports. */
public final class LinearProjection {
    private final AbstractModel model;
    private final TensorRef weight;
    private final int inputWidth;
    private final int outputWidth;
    private final String name;

    public LinearProjection(AbstractModel model, TensorRef weight, int inputWidth, int outputWidth, String name) {
        this.model = Objects.requireNonNull(model, "model");
        this.weight = Objects.requireNonNull(weight, "weight");
        this.inputWidth = inputWidth;
        this.outputWidth = outputWidth;
        this.name = Objects.requireNonNull(name, "name");
        if (weight.shape().first() != outputWidth || weight.shape().last() != inputWidth) {
            throw new IllegalArgumentException(name + " weight shape " + weight.shape()
                    + " does not match [" + outputWidth + ", " + inputWidth + "]");
        }
    }

    /** Applies {@code hiddenStates @ weight.T} without a bias term. */
    public TensorRef forward(TensorRef hiddenStates) {
        if (hiddenStates.shape().last() != inputWidth) {
            throw new IllegalArgumentException(name + " input width " + hiddenStates.shape().last()
                    + " does not match " + inputWidth);
        }
        TensorRef output = model.makeDenseTensorRef(hiddenStates.shape().first(), outputWidth);
        model.getLighter().batchDotProduct(new BatchDotProduct()
                .result(output)
                .a(hiddenStates)
                .b(weight)
                .aColumnOffset(0)
                .bColumnOffset(0)
                .columnLength(inputWidth)
                .resultRowOffset(0)
                .bRowOffset(0)
                .rowChunkSize(outputWidth));
        return output;
    }

    public TensorRef weight() {
        return weight;
    }
}
