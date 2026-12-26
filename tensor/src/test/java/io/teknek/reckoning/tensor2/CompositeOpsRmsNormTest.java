package io.teknek.reckoning.tensor2;

import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class CompositeOpsRmsNormTest {
    @Test
    void rmsNormSupportsBf16StorageWithF32Accumulation() {
        Lighter lighter = new Lighter();
        try (TensorRef input = tensor(lighter, DType.BF16, new float[][] {
                {1.0f, -2.0f, 3.0f, 0.5f, -0.25f},
                {2.0f, 1.0f, -1.5f, 4.0f, 0.125f}
        });
             TensorRef weights = tensor(lighter, DType.F32, new float[][] {
                     {1.0f, 0.5f, 2.0f, -1.0f, 0.25f}
             });
             TensorRef output = lighter.allocate(DType.BF16, TensorShape.of(2, 5))) {
            new CompositeOps(lighter).rmsNorm(output, input, weights, 1.0e-6f, 0.0f);

            for (int row = 0; row < 2; row++) {
                float sumSquares = 0.0f;
                for (int column = 0; column < 5; column++) {
                    float value = input.get(row, column);
                    sumSquares += value * value;
                }
                float inverse = (float) (1.0 / Math.sqrt(sumSquares / 5.0f + 1.0e-6f));
                for (int column = 0; column < 5; column++) {
                    assertEquals(input.get(row, column) * inverse * weights.get(0, column),
                            output.get(row, column), 0.02f);
                }
            }
        }
    }

    @Test
    void groupedRmsNormSupportsBf16StorageAndTailColumns() {
        Lighter lighter = new Lighter();
        try (TensorRef target = tensor(lighter, DType.BF16, new float[][] {
                {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f}
        });
             TensorRef weights = tensor(lighter, DType.F32, new float[][] {
                     {1.0f, 0.5f, 2.0f}
             })) {
            new CompositeOps(lighter).groupedRmsNormInPlace(target, 2, 3, 1.0e-6f, weights);

            assertEquals(1.0f / (float) Math.sqrt(14.0f / 3.0f), target.get(0, 0), 0.02f);
            assertEquals(2.0f / (float) Math.sqrt(14.0f / 3.0f) * 0.5f, target.get(0, 1), 0.02f);
            assertEquals(3.0f / (float) Math.sqrt(14.0f / 3.0f) * 2.0f, target.get(0, 2), 0.02f);
            assertEquals(4.0f / (float) Math.sqrt(77.0f / 3.0f), target.get(0, 3), 0.02f);
            assertEquals(5.0f / (float) Math.sqrt(77.0f / 3.0f) * 0.5f, target.get(0, 4), 0.02f);
            assertEquals(6.0f / (float) Math.sqrt(77.0f / 3.0f) * 2.0f, target.get(0, 5), 0.02f);
        }
    }

    private static TensorRef tensor(Lighter lighter, DType dtype, float[][] values) {
        TensorRef result = lighter.allocate(dtype, TensorShape.of(values.length, values[0].length));
        for (int row = 0; row < values.length; row++) {
            for (int column = 0; column < values[row].length; column++) {
                result.set(values[row][column], row, column);
            }
        }
        return result;
    }
}
