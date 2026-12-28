package io.teknek.reckoning.tensor2;

import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;

/**
 * A single-request Conv1D plan with persistent flattened weights and workspaces.
 *
 * <p>The plan is synchronized because its workspaces are reused. Model runtimes
 * should create one plan per concurrently executing request.</p>
 */
public final class Conv1DPrepared implements AutoCloseable {
    private final Lighter lighter;
    private final TensorRef weight;
    private final TensorRef packedWeight;
    private final int stride;
    private final int padding;
    private final int dilation;
    private final int groups;
    private TensorRef patchWorkspace;
    private TensorRef gemmWorkspace;

    public Conv1DPrepared(Lighter lighter, TensorRef weight, int stride, int padding,
            int dilation, int groups) {
        this.lighter = lighter;
        this.weight = weight;
        this.stride = stride;
        this.padding = padding;
        this.dilation = dilation;
        this.groups = groups;
        if (weight.dType() != DType.F32 || groups != 1) {
            throw new IllegalArgumentException("Prepared Conv1D currently requires dense F32 groups=1 weights");
        }
        int outputChannels = weight.shape().dim(0);
        int columns = weight.shape().dim(1) * weight.shape().dim(2);
        packedWeight = lighter.allocate(DType.F32, TensorShape.of(outputChannels, columns));
        for (int outputChannel = 0; outputChannel < outputChannels; outputChannel++) {
            for (int column = 0; column < columns; column++) {
                packedWeight.set(weight.get(outputChannel, column / weight.shape().dim(2),
                                column % weight.shape().dim(2)), outputChannel, column);
            }
        }
    }

    public synchronized TensorRef forward(TensorRef input) {
        Conv1D operation = new Conv1D().input(input).weight(weight)
                .stride(stride).padding(padding).dilation(dilation).groups(groups)
                .packedWeight(packedWeight);
        int rows = Math.toIntExact(operation.outputShape().dim(0) * operation.outputShape().dim(2));
        int columns = weight.shape().dim(1) * weight.shape().dim(2);
        int outputChannels = weight.shape().dim(0);
        if (patchWorkspace == null || patchWorkspace.shape().first() != rows
                || patchWorkspace.shape().last() != columns) {
            if (patchWorkspace != null) patchWorkspace.close();
            if (gemmWorkspace != null) gemmWorkspace.close();
            patchWorkspace = lighter.allocate(DType.F32, TensorShape.of(rows, columns));
            gemmWorkspace = lighter.allocate(DType.F32, TensorShape.of(rows, outputChannels));
        }
        return lighter.conv1d(operation.patchWorkspace(patchWorkspace).gemmWorkspace(gemmWorkspace));
    }

    @Override
    public synchronized void close() {
        if (patchWorkspace != null) patchWorkspace.close();
        if (gemmWorkspace != null) gemmWorkspace.close();
        packedWeight.close();
        weight.close();
    }
}
