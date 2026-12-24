package io.teknek.reckoning.tensor2;

import io.dropwizard.metrics5.MetricRegistry;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import org.junit.jupiter.api.Test;

import java.util.Map;

/** Temporary local diagnostic for BroadcastMultiplyTuner. Do not commit. */
class BroadcastMultiplyTunerSmokeTest {
    @Test
    void printsTunerChoicesAndTimings() {
        MetricRegistry metrics = new MetricRegistry();
        Lighter lighter = new Lighter(metrics, Map.of(TensorProviderKind.PANAMA, new PanamaOps()));
        int[][][] shapes = {
                {{1, 8, 64, 256}, {1, 1, 64, 256}},
                {{2, 4, 17, 33}, {1, 1, 17, 33}},
                {{3, 7, 31}, {1, 7, 31}}
        };
        for (int round = 0; round < 20; round++) {
            for (int[][] pair : shapes) {
                try (TensorRef left = lighter.allocate(DType.F32, TensorShape.of(pair[0]));
                     TensorRef right = lighter.allocate(DType.F32, TensorShape.of(pair[1]))) {
                    fill(left, round + 17);
                    fill(right, round + 29);
                    try (TensorRef output = lighter.multiply(left, right)) {
                        output.get(TensorLayouts.coordinates(output.shape(), 0));
                    }
                }
            }
        }
        metrics.getMeters().forEach((name, meter) -> {
            if (name.toString().startsWith("tensor2.multiply.tuner.")) {
                System.out.printf("%s count=%d%n", name, meter.getCount());
            }
        });
        metrics.getTimers().forEach((name, timer) -> {
            if (name.toString().startsWith("tensor2.multiply.tuner.")) {
                System.out.printf("%s count=%d mean_ns=%.0f p50_ns=%.0f%n", name, timer.getCount(),
                        timer.getSnapshot().getMean(), timer.getSnapshot().getMedian());
            }
        });
    }

    private static void fill(TensorRef tensor, int seed) {
        int[] coordinates = new int[tensor.dims()];
        for (int flat = 0; flat < tensor.shape().size(); flat++) {
            int remaining = flat;
            for (int dimension = tensor.dims() - 1; dimension >= 0; dimension--) {
                coordinates[dimension] = remaining % tensor.shape().dim(dimension);
                remaining /= tensor.shape().dim(dimension);
            }
            tensor.set((flat + seed) % 31 / 31.0f, coordinates);
        }
    }
}
