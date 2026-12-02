package io.teknek.reckoning.generator2;

import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import io.teknek.reckoning.tensor2.Lighter;
import io.teknek.reckoning.tensor2.TensorRef;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class LayerNorm2ParityTest {
    @Test
    void matchesScalarReferenceAtXlmRobertaWidth() {
        Lighter lighter = new Lighter();
        try (TensorRef input = lighter.allocate(DType.F32, TensorShape.of(2, 768));
             TensorRef weights = lighter.allocate(DType.F32, TensorShape.of(1, 768));
             TensorRef bias = lighter.allocate(DType.F32, TensorShape.of(1, 768))) {
            for (int row = 0; row < 2; row++) {
                for (int column = 0; column < 768; column++) {
                    input.set(((row * 17 + column * 31) % 257 - 128) / 9.0f, row, column);
                    weights.set(0.5f + (column % 7) / 10.0f, 0, column);
                    bias.set((column % 5 - 2) / 10.0f, 0, column);
                }
            }
            try (TensorRef actual = lighter.allocate(DType.F32, TensorShape.of(2, 768))) {
                LayerNorm2.performLayerNorm(input, actual, weights, bias, 1.0e-5f, 0, 768, 768);
                for (int row = 0; row < 2; row++) {
                    float sum = 0.0f;
                    float sumSquared = 0.0f;
                    for (int column = 0; column < 768; column++) {
                        float value = input.get(row, column);
                        sum += value;
                        sumSquared += value * value;
                    }
                    float mean = sum / 768.0f;
                    float variance = sumSquared / 768.0f - mean * mean;
                    float inverseStddev = (float) (1.0 / Math.sqrt(variance + 1.0e-5f));
                    for (int column = 0; column < 768; column++) {
                        float expected = (input.get(row, column) - mean) * inverseStddev
                                * weights.get(0, column) + bias.get(0, column);
                        assertEquals(expected, actual.get(row, column), 1.0e-5f,
                                "row=" + row + " column=" + column);
                    }
                }
            }
        }
    }
}
