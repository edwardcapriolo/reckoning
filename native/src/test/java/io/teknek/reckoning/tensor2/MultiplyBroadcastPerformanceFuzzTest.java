package io.teknek.reckoning.tensor2;

import io.dropwizard.metrics5.MetricRegistry;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.Map;
import java.util.Random;
import java.util.stream.Stream;

/** Timed broadcast-multiply cases retained by the tensor2 performance gate. */
@Tensor2PerformanceCase
class MultiplyBroadcastPerformanceFuzzTest {
    @ParameterizedTest(name = "multiply {0} by {1}")
    @MethodSource("cases")
    void multiplyBroadcastPerformance(int[] leftShape, int[] rightShape) {
        Lighter lighter = new Lighter(new MetricRegistry(),
                Map.of(TensorProviderKind.PANAMA, new PanamaOps()));
        try (TensorRef left = lighter.allocate(DType.F32, TensorShape.of(leftShape));
             TensorRef right = lighter.allocate(DType.F32, TensorShape.of(rightShape))) {
            fill(left, 17);
            fill(right, 29);
            for (int iteration = 0; iteration < 8; iteration++) {
                try (TensorRef output = lighter.multiply(left, right)) {
                    if (output.shape().size() == 0) {
                        throw new AssertionError("Multiply returned an empty tensor");
                    }
                }
            }
        }
    }

    static Stream<Arguments> cases() {
        return Stream.of(
                Arguments.of(new int[] {1, 8, 64, 256}, new int[] {1, 1, 64, 256}),
                Arguments.of(new int[] {2, 4, 17, 33}, new int[] {1, 1, 17, 33}),
                Arguments.of(new int[] {3, 7, 31}, new int[] {1, 7, 31}));
    }

    private static void fill(TensorRef tensor, int seed) {
        Random random = new Random(seed);
        int[] coordinates = new int[tensor.dims()];
        for (int flat = 0; flat < tensor.shape().size(); flat++) {
            int remaining = flat;
            for (int dimension = tensor.dims() - 1; dimension >= 0; dimension--) {
                coordinates[dimension] = remaining % tensor.shape().dim(dimension);
                remaining /= tensor.shape().dim(dimension);
            }
            tensor.set(random.nextFloat() - 0.5f, coordinates);
        }
    }
}
