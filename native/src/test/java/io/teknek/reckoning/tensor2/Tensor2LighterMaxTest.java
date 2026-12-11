package io.teknek.reckoning.tensor2;

import io.dropwizard.metrics5.MetricRegistry;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import org.junit.jupiter.api.Test;

import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class Tensor2LighterMaxTest {
    @Test
    void panamaWritesMaximumToScalarTensor() {
        Lighter lighter = new Lighter(new MetricRegistry(), Map.of(TensorProviderKind.PANAMA, new PanamaOps()));
        try (TensorRef input = lighter.allocate(DType.F32, TensorShape.of(2, 65));
             TensorRef output = lighter.allocate(DType.F32, TensorShape.of(1, 1))) {
            for (int column = 0; column < 65; column++) {
                input.set(column == 47 ? 99.0f : -column, 1, column);
            }
            lighter.max(new Max(input).into(output).row(1).offsetAndLength(3, 50));
            assertEquals(99.0f, output.get(0, 0));
        }
    }

    @Test
    void nativeSimdReturnsLastDimensionValuesAndFirstIndices() {
        try (NativeOps nativeOps = new NativeOps()) {
            Lighter lighter = new Lighter(new MetricRegistry(), Map.of(TensorProviderKind.SIMD, nativeOps));
            try (TensorRef input = lighter.allocate(DType.F32, TensorShape.of(2, 3, 4, 65))) {
                int rows = Math.toIntExact(input.size() / input.shape().last());
                for (int row = 0; row < rows; row++) {
                    int[] coordinates = new int[] { row / 12, row / 4 % 3, row % 4, 0 };
                    for (int column = 0; column < 65; column++) {
                        coordinates[3] = column;
                        input.set(-column, coordinates);
                    }
                    coordinates[3] = row == 0 ? 9 : (row * 7) % 65;
                    input.set(row + 100.0f, coordinates);
                }
                int[] tiedCoordinates = new int[] { 0, 0, 0, 9 };
                input.set(100.0f, tiedCoordinates);
                tiedCoordinates[3] = 41;
                input.set(100.0f, tiedCoordinates);
                int[] nanCoordinates = new int[] { 0, 0, 1, 7 };
                input.set(Float.NaN, nanCoordinates);
                int[] laterMaximum = new int[] { 0, 0, 1, 64 };
                input.set(1000.0f, laterMaximum);

                try (MaxReductionResult result = lighter.max(new MaxReduction(input).dim(-1).keepDim(true))) {
                    assertEquals(TensorShape.of(2, 3, 4, 1), result.values().shape());
                    assertEquals(100.0f, result.values().get(0, 0, 0, 0));
                    assertEquals(9.0f, result.indices().get(0, 0, 0, 0));
                    assertTrue(Float.isNaN(result.values().get(0, 0, 1, 0)));
                    assertEquals(7.0f, result.indices().get(0, 0, 1, 0));
                }
            }
        }
    }
}
