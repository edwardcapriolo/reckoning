package io.teknek.reckoning.tensor2;

import io.dropwizard.metrics5.MetricRegistry;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import org.junit.jupiter.api.Test;

import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TorchAttentionSoftmaxNativeTest {
    @Test
    void nativeProviderExecutesMaxSubtractAndF32SoftmaxInSourceOrder() {
        int rows = 6;
        int columns = 65;
        try (NativeOps nativeOps = new NativeOps()) {
            Lighter lighter = new Lighter(new MetricRegistry(), Map.of(TensorProviderKind.SIMD, nativeOps));
            CompositeOps composites = new CompositeOps(lighter);
            try (TensorRef scores = lighter.allocate(DType.F32, TensorShape.of(1, 2, 3, columns));
                 TensorRef fused = lighter.allocate(DType.F32, TensorShape.of(1, 2, 3, columns))) {
                for (int row = 0; row < rows; row++) {
                    int[] coordinates = TensorLayouts.coordinates(scores.shape(), row * columns);
                    for (int column = 0; column < columns; column++) {
                        coordinates[3] = column;
                        float value = ((row * 17 + column * 7) % 53 - 26) * 1.3f;
                        scores.set(value, coordinates);
                        fused.set(value, coordinates);
                    }
                }
                int[] tieA = { 0, 0, 0, 8 };
                int[] tieB = { 0, 0, 0, 33 };
                scores.set(90.0f, tieA);
                scores.set(90.0f, tieB);
                fused.set(90.0f, tieA);
                fused.set(90.0f, tieB);

                try (MaxReductionResult maximum = lighter.max(new MaxReduction(scores).dim(-1).keepDim(true));
                     TensorRef shifted = lighter.subtract(scores, maximum.values());
                     TensorRef softmaxF32 = lighter.softmax(new Softmax(shifted).dim(-1).dtype(DType.F32))) {
                    assertEquals(8.0f, maximum.indices().get(0, 0, 0, 0));
                    for (int row = 0; row < rows; row++) {
                        try (TensorRef fusedRow = fused.slice(0, row / 3, row % 3)) {
                            composites.scaledSoftMax(new ScaledSoftMax(1.0f).target(fusedRow)
                                    .offsetAndLength(0, columns));
                        }
                    }

                    for (int row = 0; row < rows; row++) {
                        float sum = 0.0f;
                        for (int column = 0; column < columns; column++) {
                            int[] coordinates = TensorLayouts.coordinates(softmaxF32.shape(), row * columns + column);
                            float probability = softmaxF32.get(coordinates);
                            sum += probability;
                            float fusedProbability = fused.get(coordinates);
                            assertEquals(fusedProbability, probability, 2.0e-5f,
                                    "row=" + row + " column=" + column);
                        }
                        assertEquals(1.0f, sum, 2.0e-5f, "row=" + row);
                    }
                }
            }
        }
    }
}
