package io.teknek.reckoning.tensor2;

import io.dropwizard.metrics5.MetricRegistry;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import org.junit.jupiter.api.Test;

import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class Conv1DTest {
    @Test
    void panamaAndLighterMatchNaiveAcrossGroupsPaddingStrideAndDilation() {
        int[][] cases = {
                {1, 1, 3, 2, 3, 1, 0, 1, 1},
                {2, 2, 5, 4, 3, 2, 1, 1, 1},
                {1, 4, 9, 6, 3, 2, 2, 1, 2},
                {2, 4, 11, 8, 2, 3, 1, 2, 1},
                {1, 6, 13, 6, 4, 1, 3, 2, 3}
        };
        for (int[] testCase : cases) {
            compareCase(testCase);
        }
    }

    @Test
    void validatesConv1DShapesAndParameters() {
        Allocator allocator = new Allocator();
        try (TensorRef input = allocator.allocate(DType.F32, TensorShape.of(1, 3, 8));
             TensorRef weight = allocator.allocate(DType.F32, TensorShape.of(4, 2, 3))) {
            Conv1D operation = new Conv1D().input(input).weight(weight).groups(2);
            assertThrows(IllegalArgumentException.class, operation::validate);
        }
    }

    @Test
    void materializesNonContiguousInputAtConv1DBoundaryAndCountsIt() {
        MetricRegistry metrics = new MetricRegistry();
        Lighter lighter = new Lighter(metrics, Map.of(TensorProviderKind.NAIVE, new NaiveOps()));
        try (TensorRef sequenceLast = lighter.allocate(DType.F32, TensorShape.of(1, 3, 2));
             TensorRef weight = lighter.allocate(DType.F32, TensorShape.of(2, 1, 2));
             TensorRef bias = lighter.allocate(DType.F32, TensorShape.of(1, 2));
             TensorRef channelFirst = lighter.view(new TransposeView().source(sequenceLast).dimensions(1, 2))) {
            sequenceLast.set(1.0f, 0, 0, 0);
            sequenceLast.set(2.0f, 0, 0, 1);
            sequenceLast.set(3.0f, 0, 1, 0);
            sequenceLast.set(4.0f, 0, 1, 1);
            sequenceLast.set(5.0f, 0, 2, 0);
            sequenceLast.set(6.0f, 0, 2, 1);
            for (int channel = 0; channel < 2; channel++) {
                weight.set(1.0f, channel, 0, 0);
                weight.set(1.0f, channel, 0, 1);
                bias.set(0.0f, 0, channel);
            }

            try (TensorRef output = lighter.conv1d(new Conv1D()
                    .input(channelFirst)
                    .weight(weight)
                    .bias(bias)
                    .groups(2))) {
                assertEquals(TensorShape.of(1, 2, 2), output.shape());
                assertEquals(4.0f, output.get(0, 0, 0));
                assertEquals(8.0f, output.get(0, 0, 1));
                assertEquals(6.0f, output.get(0, 1, 0));
                assertEquals(10.0f, output.get(0, 1, 1));
            }
        }
        assertEquals(1L, metrics.getCounters().values().stream()
                .mapToLong(counter -> counter.getCount()).sum());
    }

    @Test
    void reportsExpectedOutputShape() {
        Allocator allocator = new Allocator();
        try (TensorRef input = allocator.allocate(DType.F32, TensorShape.of(1, 2, 13));
             TensorRef weight = allocator.allocate(DType.F32, TensorShape.of(4, 2, 3))) {
            Conv1D operation = new Conv1D().input(input).weight(weight).stride(2).padding(1).dilation(2);
            assertArrayEquals(new int[] {1, 4, 6}, operation.outputShape().shapeArray());
        }
    }

    private static void compareCase(int[] values) {
        int batch = values[0];
        int inputChannels = values[1];
        int inputLength = values[2];
        int outputChannels = values[3];
        int kernel = values[4];
        int stride = values[5];
        int padding = values[6];
        int dilation = values[7];
        int groups = values[8];
        Allocator allocator = new Allocator();
        try (TensorRef input = allocator.allocate(DType.F32, TensorShape.of(batch, inputChannels, inputLength));
             TensorRef weight = allocator.allocate(DType.F32,
                     TensorShape.of(outputChannels, inputChannels / groups, kernel));
             TensorRef bias = allocator.allocate(DType.F32, TensorShape.of(outputChannels))) {
            fill(input, 0x11 + inputLength);
            fill(weight, 0x31 + kernel);
            fill(bias, 0x51 + outputChannels);
            Conv1D base = new Conv1D().input(input).weight(weight).bias(bias)
                    .stride(stride).padding(padding).dilation(dilation).groups(groups);
            TensorRef expected = allocator.allocate(DType.F32, base.outputShape());
            TensorRef actual = allocator.allocate(DType.F32, base.outputShape());
            try (expected; actual) {
                assertTrue(new NaiveOps().conv1d(base.output(expected)).isRight());
                Conv1D panama = new Conv1D().input(input).weight(weight).bias(bias).output(actual)
                        .stride(stride).padding(padding).dilation(dilation).groups(groups);
                assertTrue(new PanamaOps().conv1d(panama).isRight());
                assertTensorEquals(expected, actual, "Panama");

                TensorRef lighterOutput = new Lighter(new MetricRegistry(), Map.of(
                        TensorProviderKind.PANAMA, new PanamaOps(),
                        TensorProviderKind.NAIVE, new NaiveOps())).conv1d(
                        new Conv1D().input(input).weight(weight).bias(bias)
                                .stride(stride).padding(padding).dilation(dilation).groups(groups));
                try (lighterOutput) {
                    assertTensorEquals(expected, lighterOutput, "Lighter");
                }
            }
        }
    }

    private static void fill(TensorRef tensor, int seed) {
        Random random = new Random(seed);
        int[] coordinates = new int[tensor.dims()];
        for (int index = 0; index < tensor.size(); index++) {
            int remaining = index;
            for (int dimension = tensor.dims() - 1; dimension >= 0; dimension--) {
                coordinates[dimension] = remaining % tensor.shape().dim(dimension);
                remaining /= tensor.shape().dim(dimension);
            }
            tensor.set((random.nextFloat() - 0.5f) * 2.0f, coordinates);
        }
    }

    private static void assertTensorEquals(TensorRef expected, TensorRef actual, String path) {
        assertArrayEquals(expected.shape().shapeArray(), actual.shape().shapeArray(), path + " shape");
        int[] coordinates = new int[expected.dims()];
        for (int index = 0; index < expected.size(); index++) {
            int remaining = index;
            for (int dimension = expected.dims() - 1; dimension >= 0; dimension--) {
                coordinates[dimension] = remaining % expected.shape().dim(dimension);
                remaining /= expected.shape().dim(dimension);
            }
            assertEquals(expected.get(coordinates), actual.get(coordinates), 1e-5f,
                    path + " index=" + index);
        }
    }
}
