package io.teknek.reckoning.generator2;

import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.tensor2.BatchDotProduct;
import io.teknek.reckoning.tensor.TensorShape;
import io.teknek.reckoning.tensor2.ReshapeView;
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
        if (hiddenStates.dims() != 2 && hiddenStates.dims() != 3) {
            throw new IllegalArgumentException(name + " expects rank 2 or rank 3 input but got "
                    + hiddenStates.shape());
        }
        int batch = hiddenStates.dims() == 3 ? hiddenStates.shape().dim(0) : -1;
        int sequence = hiddenStates.dims() == 3 ? hiddenStates.shape().dim(1) : -1;
        int rows = hiddenStates.dims() == 3
                ? Math.multiplyExact(batch, sequence)
                : hiddenStates.shape().first();
        TensorRef projectionInput = hiddenStates;
        if (hiddenStates.dims() == 3) {
            projectionInput = model.getLighter().view(new ReshapeView()
                    .source(hiddenStates)
                    .shape(TensorShape.of(rows, inputWidth)));
        }
        TensorRef output = model.makeDenseTensorRef(rows, outputWidth);
        model.getLighter().batchDotProduct(new BatchDotProduct()
                .result(output)
                .a(projectionInput)
                .b(weight)
                .aColumnOffset(0)
                .bColumnOffset(0)
                .columnLength(inputWidth)
                .resultRowOffset(0)
                .bRowOffset(0)
                .rowChunkSize(outputWidth));
        if (hiddenStates.dims() == 3) {
            return model.getLighter().view(new ReshapeView()
                    .source(output)
                    .shape(TensorShape.of(batch, sequence, outputWidth)));
        }
        return output;
    }

    public TensorRef weight() {
        return weight;
    }
}
