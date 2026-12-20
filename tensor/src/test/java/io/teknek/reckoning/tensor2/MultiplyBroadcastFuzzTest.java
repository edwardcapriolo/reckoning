package io.teknek.reckoning.tensor2;

import io.dropwizard.metrics5.MetricRegistry;
import io.teknek.reckoning.tensor.TensorShape;
import io.teknek.reckoning.tensor.TensorTestSupport;
import org.junit.jupiter.api.Test;

import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class MultiplyBroadcastFuzzTest {
    private static final int[] DIMENSION_CHOICES = {1, 2, 3, 5, 7, 15, 17, 31, 33};

    @Test
    void randomCompatibleBroadcastShapesMatchNaiveAndPanama() {
        Lighter naive = new Lighter(new MetricRegistry(), Map.of(TensorProviderKind.NAIVE, new NaiveOps()));
        Lighter panama = new Lighter(new MetricRegistry(), Map.of(TensorProviderKind.PANAMA, new PanamaOps()));
        Random random = new Random(0x5EEDBEEF);

        for (int test = 0; test < 100; test++) {
            int outputRank = 1 + random.nextInt(4);
            int[] outputShape = randomShape(random, outputRank, false);
            int[] leftShape = broadcastOperandShape(random, outputShape, outputRank);
            int[] rightShape = broadcastOperandShape(random, outputShape, outputRank);
            if (leftShape.length < outputRank && rightShape.length < outputRank) {
                rightShape = outputShape.clone();
            }

            try (TensorRef leftExpected = tensor(random, leftShape);
                 TensorRef rightExpected = tensor(random, rightShape);
                 TensorRef leftActual = copy(leftExpected);
                 TensorRef rightActual = copy(rightExpected);
                 TensorRef expected = naive.multiply(leftExpected, rightExpected);
                 TensorRef actual = panama.multiply(leftActual, rightActual)) {
                assertArrayEquals(expected.shape().shapeArray(), actual.shape().shapeArray(),
                        "shape test=" + test);
                assertEquals(expected.shape().size(), actual.shape().size());
                for (int flat = 0; flat < expected.shape().size(); flat++) {
                    int[] coordinates = coordinates(expected.shape(), flat);
                    assertEquals(expected.get(coordinates), actual.get(coordinates), 1.0e-6f,
                            "test=" + test + " coordinates=" + java.util.Arrays.toString(coordinates)
                                    + " left=" + java.util.Arrays.toString(leftShape)
                                    + " right=" + java.util.Arrays.toString(rightShape));
                }
            }
        }
    }

    @Test
    void randomIncompatibleBroadcastShapesAreRejected() {
        Lighter lighter = new Lighter(new MetricRegistry(), Map.of(TensorProviderKind.PANAMA, new PanamaOps()));
        Random random = new Random(0xBAD5A9E);

        for (int test = 0; test < 100; test++) {
            int rank = 1 + random.nextInt(4);
            int[] leftShape = randomShape(random, rank, false);
            int[] rightShape = leftShape.clone();
            int dimension = random.nextInt(rank);
            leftShape[dimension] = leftShape[dimension] == 1 ? 2 : leftShape[dimension];
            rightShape[dimension] = leftShape[dimension] == 2 ? 3 : 2;
            try (TensorRef left = tensor(random, leftShape);
                 TensorRef right = tensor(random, rightShape)) {
                assertThrows(IllegalArgumentException.class, () -> lighter.multiply(left, right),
                        "test=" + test + " left=" + java.util.Arrays.toString(leftShape)
                                + " right=" + java.util.Arrays.toString(rightShape));
            }
        }
    }

    private static int[] broadcastOperandShape(Random random, int[] outputShape, int outputRank) {
        int rank = 1 + random.nextInt(outputRank);
        int[] shape = new int[rank];
        int offset = outputRank - rank;
        for (int dimension = 0; dimension < rank; dimension++) {
            int outputDimension = outputShape[offset + dimension];
            shape[dimension] = outputDimension == 1 || random.nextBoolean() ? outputDimension : 1;
        }
        return shape;
    }

    private static int[] randomShape(Random random, int rank, boolean allowSingletonOnly) {
        int[] shape = new int[rank];
        for (int dimension = 0; dimension < rank; dimension++) {
            shape[dimension] = allowSingletonOnly ? 1 : DIMENSION_CHOICES[random.nextInt(DIMENSION_CHOICES.length)];
        }
        return shape;
    }

    private static TensorRef tensor(Random random, int[] shape) {
        TensorShape tensorShape = TensorShape.of(shape);
        float[] values = new float[Math.toIntExact(tensorShape.size())];
        for (int index = 0; index < values.length; index++) {
            values[index] = (random.nextInt(17) - 8) / 4.0f;
        }
        return TensorRef.owned(TensorTestSupport.tensorOf(tensorShape, values));
    }

    private static TensorRef copy(TensorRef source) {
        TensorShape shape = source.shape();
        float[] values = new float[Math.toIntExact(shape.size())];
        for (int flat = 0; flat < values.length; flat++) {
            values[flat] = source.get(coordinates(shape, flat));
        }
        return TensorRef.owned(TensorTestSupport.tensorOf(shape, values));
    }

    private static int[] coordinates(TensorShape shape, int flat) {
        int[] coordinates = new int[shape.dims()];
        int remaining = flat;
        for (int dimension = shape.dims() - 1; dimension >= 0; dimension--) {
            coordinates[dimension] = remaining % shape.dim(dimension);
            remaining /= shape.dim(dimension);
        }
        return coordinates;
    }
}
