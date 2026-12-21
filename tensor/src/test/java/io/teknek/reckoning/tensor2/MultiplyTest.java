package io.teknek.reckoning.tensor2;

import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import io.teknek.reckoning.tensor.TensorTestSupport;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class MultiplyTest {
    @Test
    void broadcastsSlicedInputsAcrossMultipleOuterAxesAndAVectorTail() {
        Lighter lighter = new Lighter();
        try (TensorRef a = lighter.allocate(DType.F32, TensorShape.of(2, 2, 1, 3, 1));
             TensorRef b = lighter.allocate(DType.F32, TensorShape.of(2, 1, 4, 1, 17));
             TensorRef left = a.slice(1);
             TensorRef right = b.slice(1)) {
            for (int i = 0; i < 2; i++) {
                for (int k = 0; k < 3; k++) {
                    left.set(1 + 3 * i + k, i, 0, k, 0);
                }
            }
            for (int j = 0; j < 4; j++) {
                for (int c = 0; c < 17; c++) {
                    right.set(1 + 17 * j + c, 0, j, 0, c);
                }
            }
            try (TensorRef out = lighter.multiply(left, right)) {
                assertArrayEquals(new int[] {2, 4, 3, 17}, out.shape().shapeArray());
                for (int i = 0; i < 2; i++) {
                    for (int j = 0; j < 4; j++) {
                        for (int k = 0; k < 3; k++) {
                            for (int c = 0; c < 17; c++) {
                                assertEquals((1 + 3 * i + k) * (1 + 17 * j + c), out.get(i, j, k, c));
                            }
                        }
                    }
                }
            }
        }
    }

    @Test
    void multipliesEqualRankMatrices() {
        try (TensorRef left = TensorRef.owned(TensorTestSupport.tensorOf(2, 2,
                     2, 8,
                     3, 4));
             TensorRef right = TensorRef.owned(TensorTestSupport.tensorOf(2, 2,
                     1, -2,
                     5, 2));
             TensorRef result = new Lighter().multiply(left, right)) {
            assertArrayEquals(new int[] {2, 2}, result.shape().shapeArray());
            assertEquals(2.0f, result.get(0, 0));
            assertEquals(-16.0f, result.get(0, 1));
            assertEquals(15.0f, result.get(1, 0));
            assertEquals(8.0f, result.get(1, 1));
        }
    }

    @Test
    void broadcastsTrailingVectorAcrossMatrix() {
        try (TensorRef left = TensorRef.owned(TensorTestSupport.tensorOf(2, 2,
                     2, 8,
                     3, 4));
             TensorRef right = TensorRef.owned(TensorTestSupport.tensorOf(TensorShape.of(2),
                     1, -2));
             TensorRef result = new Lighter().multiply(left, right)) {
            assertArrayEquals(new int[] {2, 2}, result.shape().shapeArray());
            assertEquals(2.0f, result.get(0, 0));
            assertEquals(-16.0f, result.get(0, 1));
            assertEquals(3.0f, result.get(1, 0));
            assertEquals(-8.0f, result.get(1, 1));
        }
    }

    @Test
    void broadcastsLeadingDimensionsIntoThreeDimensionalOutput() {
        try (TensorRef left = TensorRef.owned(TensorTestSupport.tensorOf(TensorShape.of(2, 2),
                     2, 8,
                     3, 4));
             TensorRef right = TensorRef.owned(TensorTestSupport.tensorOf(TensorShape.of(3, 2, 2),
                     1, 2, 3, 4,
                     5, 6, 7, 8,
                     9, 1, 2, 3));
             TensorRef result = new Lighter().multiply(left, right)) {
            assertArrayEquals(new int[] {3, 2, 2}, result.shape().shapeArray());
            assertEquals(2.0f, result.get(0, 0, 0));
            assertEquals(16.0f, result.get(0, 1, 1));
            assertEquals(10.0f, result.get(1, 0, 0));
            assertEquals(12.0f, result.get(2, 1, 1));
        }
    }

    @Test
    void rejectsIncompatibleBroadcastShapes() {
        try (TensorRef left = TensorRef.owned(TensorTestSupport.tensorOf(2, 2,
                     2, 8,
                     3, 4));
             TensorRef vector = TensorRef.owned(TensorTestSupport.tensorOf(TensorShape.of(3),
                     1, 2, 3));
             TensorRef middleMismatch = TensorRef.owned(TensorTestSupport.tensorOf(TensorShape.of(2, 3, 2),
                     1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12))) {
            Lighter lighter = new Lighter();
            assertThrows(IllegalArgumentException.class, () -> lighter.multiply(left, vector));
            assertThrows(IllegalArgumentException.class, () -> lighter.multiply(left, middleMismatch));
        }
    }

    @Test
    void panamaMultipliesRankFourTensorWithUnsqueezedView() {
        Lighter lighter = new Lighter();
        try (TensorRef left = TensorRef.owned(TensorTestSupport.tensorOf(TensorShape.of(2, 2, 3, 4),
                     1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                     13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
                     25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36,
                     37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48));
             TensorRef cos = TensorRef.owned(TensorTestSupport.tensorOf(TensorShape.of(3, 4),
                     1, 2, 3, 4,
                     5, 6, 7, 8,
                     9, 10, 11, 12));
             TensorRef first = lighter.view(new UnsqueezeView().source(cos).dimension(0));
             TensorRef broadcastCos = lighter.view(new UnsqueezeView().source(first).dimension(0));
             TensorRef output = TensorRef.owned(TensorTestSupport.tensorOf(TensorShape.of(2, 2, 3, 4),
                     new float[48]))) {
            Multiply operation = new Multiply(left, broadcastCos);
            operation.output(output);
            assertEquals(true, new PanamaOps().multiply(operation).isRight());
            assertEquals(1.0f, output.get(0, 0, 0, 0));
            assertEquals(4.0f, output.get(0, 0, 0, 1));
            assertEquals(576.0f, output.get(1, 1, 2, 3));
        }
    }
}
