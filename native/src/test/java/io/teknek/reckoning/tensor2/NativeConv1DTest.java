package io.teknek.reckoning.tensor2;

import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assumptions.assumeTrue;
import static org.junit.jupiter.api.Assertions.assertEquals;

class NativeConv1DTest {
    @Test
    void nativeF32Conv1DMatchesNaive() {
        assumeTrue(NativeOps.isAvailable(), "native tensor2 library is unavailable");
        Allocator allocator = new Allocator();
        try (TensorRef input = allocator.allocate(DType.F32, TensorShape.of(2, 4, 11));
             TensorRef weight = allocator.allocate(DType.F32, TensorShape.of(6, 4, 3));
             TensorRef bias = allocator.allocate(DType.F32, TensorShape.of(6))) {
            fill(input, 0.13f);
            fill(weight, -0.27f);
            fill(bias, 0.41f);
            Conv1D base = new Conv1D().input(input).weight(weight).bias(bias)
                    .stride(2).padding(1).dilation(1).groups(1);
            try (TensorRef expected = allocator.allocate(DType.F32, base.outputShape());
                 TensorRef actual = allocator.allocate(DType.F32, base.outputShape())) {
                new NaiveOps().conv1d(base.output(expected));
                NativeOps nativeOps = new NativeOps();
                try {
                    nativeOps.conv1d(new Conv1D().input(input).weight(weight).bias(bias).output(actual)
                            .stride(2).padding(1).dilation(1).groups(1));
                } finally {
                    nativeOps.close();
                }
                for (int b = 0; b < actual.shape().dim(0); b++) {
                    for (int channel = 0; channel < actual.shape().dim(1); channel++) {
                        for (int time = 0; time < actual.shape().dim(2); time++) {
                            assertEquals(expected.get(b, channel, time), actual.get(b, channel, time), 1e-5f,
                                    "b=" + b + " channel=" + channel + " time=" + time);
                        }
                    }
                }
            }
        }
    }

    private static void fill(TensorRef tensor, float seed) {
        int[] coordinates = new int[tensor.dims()];
        for (int index = 0; index < tensor.size(); index++) {
            int remaining = index;
            for (int dimension = tensor.dims() - 1; dimension >= 0; dimension--) {
                coordinates[dimension] = remaining % tensor.shape().dim(dimension);
                remaining /= tensor.shape().dim(dimension);
            }
            tensor.set(seed + index * 0.017f, coordinates);
        }
    }
}
