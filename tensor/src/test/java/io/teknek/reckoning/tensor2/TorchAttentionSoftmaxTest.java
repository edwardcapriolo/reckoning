package io.teknek.reckoning.tensor2;

import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TorchAttentionSoftmaxTest {
    @Test
    void separateMaxSubtractAndF32SoftmaxMatchSourceOrderedReference() {
        for (DType dtype : new DType[] { DType.F32, DType.BF16, DType.F16 }) {
            assertSourceOrderedPath(dtype, 5, 67);
        }
    }

    @Test
    void subtractionIsOutOfPlaceAndBroadcastsTheRetainedMaximum() {
        Lighter lighter = new Lighter();
        try (TensorRef scores = lighter.allocate(DType.F32, TensorShape.of(2, 4));
             TensorRef maxima = lighter.allocate(DType.F32, TensorShape.of(2, 1))) {
            for (int column = 0; column < 4; column++) {
                scores.set(column + 5.0f, 0, column);
                scores.set(10.0f - column, 1, column);
            }
            maxima.set(8.0f, 0, 0);
            maxima.set(10.0f, 1, 0);
            try (TensorRef shifted = lighter.subtract(scores, maxima)) {
                for (int column = 0; column < 4; column++) {
                    assertEquals(column + 5.0f, scores.get(0, column));
                    assertEquals(10.0f - column, scores.get(1, column));
                    assertEquals(column + 5.0f - 8.0f, shifted.get(0, column));
                    assertEquals(-column, shifted.get(1, column));
                }
                assertEquals(8.0f, maxima.get(0, 0));
                assertEquals(10.0f, maxima.get(1, 0));
            }
        }
    }

    @Test
    void softmaxRunsInF32AndReturnsAnF32TensorForAnExplicitCast() {
        Lighter lighter = new Lighter();
        try (TensorRef input = lighter.allocate(DType.BF16, TensorShape.of(2, 9))) {
            for (int row = 0; row < 2; row++) {
                for (int column = 0; column < 9; column++) {
                    input.set((column - row * 2) * 3.25f, row, column);
                }
            }
            try (TensorRef probabilities = lighter.softmax(new Softmax(input).dim(-1).dtype(DType.F32))) {
                assertEquals(DType.F32, probabilities.dType());
                for (int row = 0; row < 2; row++) {
                    float sum = 0.0f;
                    for (int column = 0; column < 9; column++) sum += probabilities.get(row, column);
                    assertEquals(1.0f, sum, 2.0e-6f);
                }
                try (TensorRef cast = lighter.reshape(probabilities, DType.BF16)) {
                    assertEquals(DType.BF16, cast.dType());
                    for (int row = 0; row < 2; row++) {
                        float sum = 0.0f;
                        for (int column = 0; column < 9; column++) sum += cast.get(row, column);
                        assertEquals(1.0f, sum, 0.01f);
                    }
                }
            }
        }
    }

    private static void assertSourceOrderedPath(DType dtype, int rows, int columns) {
        Lighter lighter = new Lighter();
        CompositeOps composites = new CompositeOps(lighter);
        try (TensorRef scores = lighter.allocate(dtype, TensorShape.of(rows, columns));
             TensorRef fused = lighter.allocate(dtype, TensorShape.of(rows, columns))) {
            for (int row = 0; row < rows; row++) {
                for (int column = 0; column < columns; column++) {
                    float value = ((row * 29 + column * 13) % 101 - 50) * 1.7f;
                    scores.set(value, row, column);
                    fused.set(value, row, column);
                }
            }

            try (MaxReductionResult maxima = lighter.max(new MaxReduction(scores).dim(-1).keepDim(true));
                 TensorRef shifted = lighter.subtract(scores, maxima.values());
                 TensorRef expectedShifted = lighter.allocate(dtype, scores.shape());
                 TensorRef softmaxF32 = lighter.softmax(new Softmax(shifted).dim(-1).dtype(DType.F32));
                 TensorRef probabilities = lighter.reshape(softmaxF32, dtype)) {
                for (int row = 0; row < rows; row++) {
                    float expectedMaximum = scores.get(row, 0);
                    int expectedIndex = 0;
                    for (int column = 1; column < columns; column++) {
                        float value = scores.get(row, column);
                        if (value > expectedMaximum) {
                            expectedMaximum = value;
                            expectedIndex = column;
                        }
                    }
                    assertEquals(expectedMaximum, maxima.values().get(row, 0));
                    assertEquals((float) expectedIndex, maxima.indices().get(row, 0));
                    for (int column = 0; column < columns; column++) {
                        expectedShifted.set(scores.get(row, column) - expectedMaximum, row, column);
                        assertEquals(expectedShifted.get(row, column), shifted.get(row, column), 0.0f,
                                "out-of-place max subtraction dtype=" + dtype + " row=" + row
                                        + " column=" + column);
                    }
                    if (dtype == DType.F16 && row == 0) {
                        assertEquals(-142.75f, shifted.get(0, 9),
                                "Pinned PyTorch 2.15 F16 out-of-place subtract reference");
                    }
                    float shiftedMaximum = Float.NEGATIVE_INFINITY;
                    for (int column = 0; column < columns; column++) {
                        shiftedMaximum = Math.max(shiftedMaximum, expectedShifted.get(row, column));
                    }
                    float[] exponential = new float[columns];
                    float sum = 0.0f;
                    for (int column = 0; column < columns; column++) {
                        exponential[column] = (float) Math.exp(expectedShifted.get(row, column) - shiftedMaximum);
                        sum += exponential[column];
                    }
                    try (TensorRef fusedRow = fused.slice(row)) {
                        composites.scaledSoftMax(new ScaledSoftMax(1.0f).target(fusedRow)
                                .offsetAndLength(0, columns));
                        for (int column = 0; column < columns; column++) {
                            float expected = exponential[column] / sum;
                            assertProbabilityClose(dtype, expected, probabilities.get(row, column), row, column,
                                    "separate source order");
                            assertProbabilityClose(dtype, expected, fusedRow.get(0, column), row, column,
                                    "scaledSoftMax fused");
                        }
                    }
                }
            }
            for (int row = 0; row < rows; row++) {
                for (int column = 0; column < columns; column++) {
                    float original = ((row * 29 + column * 13) % 101 - 50) * 1.7f;
                    assertEquals(original, scores.get(row, column), dtype == DType.F32 ? 0.0f : 0.5f,
                            "source scores must remain unchanged");
                }
            }
        }
    }

    private static void assertProbabilityClose(DType dtype, float expected, float actual,
            int row, int column, String path) {
        float tolerance = switch (dtype) {
            case F32 -> 3.0e-6f;
            case BF16 -> 0.01f;
            case F16 -> 0.002f;
            default -> throw new IllegalArgumentException("Unexpected dtype " + dtype);
        };
        assertTrue(Math.abs(expected - actual) <= tolerance,
                path + " dtype=" + dtype + " row=" + row + " column=" + column
                        + " expected=" + expected + " actual=" + actual);
    }
}
