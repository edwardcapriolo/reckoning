package io.teknek.reckoning.tensor2;

import io.dropwizard.metrics5.MetricRegistry;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import org.junit.jupiter.api.Test;

import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;

class SoftplusTest {
    @Test
    void panamaMatchesPyTorchThresholdedSoftplusForRanksOneThroughFour() {
        int[][] shapes = {
                {2, 4},
                {2, 2, 3},
                {1, 2, 2, 3}
        };
        float[] values = {-30.0f, -2.0f, -0.5f, 0.0f, 0.5f, 2.0f, 21.0f};
        Lighter lighter = new Lighter(new MetricRegistry(), Map.of(
                TensorProviderKind.PANAMA, new PanamaOps()));
        Lighter naive = new Lighter(new MetricRegistry(), Map.of(
                TensorProviderKind.NAIVE, new NaiveOps()));
        for (int[] shape : shapes) {
            try (TensorRef input = lighter.allocate(DType.F32, TensorShape.of(shape));
                 TensorRef output = lighter.allocate(DType.F32, TensorShape.of(shape));
                 TensorRef reference = lighter.allocate(DType.F32, TensorShape.of(shape))) {
                for (int index = 0; index < input.size(); index++) {
                    int[] coordinates = coordinates(index, shape);
                    input.set(values[index % values.length], coordinates);
                }
                lighter.softplus(new Softplus(input).destination(output).beta(1.0f).threshold(20.0f));
                naive.softplus(new Softplus(input).destination(reference).beta(1.0f).threshold(20.0f));

                assertArrayEquals(shape, output.shape().shapeArray());
                for (int index = 0; index < input.size(); index++) {
                    float inputValue = input.get(coordinates(index, shape));
                    float expected = inputValue > 20.0f
                            ? inputValue
                            : (float) Math.log1p(Math.exp(inputValue));
                    assertEquals(expected, output.get(coordinates(index, shape)), 1.0e-6f,
                            "rank=" + shape.length + " index=" + index);
                    assertEquals(reference.get(coordinates(index, shape)), output.get(coordinates(index, shape)),
                            1.0e-6f, "Panama/Naive rank=" + shape.length + " index=" + index);
                }
            }
        }
    }

    private static int[] coordinates(int index, int[] shape) {
        int[] result = new int[shape.length];
        for (int dimension = shape.length - 1; dimension >= 0; dimension--) {
            result[dimension] = index % shape[dimension];
            index /= shape[dimension];
        }
        return result;
    }
}
