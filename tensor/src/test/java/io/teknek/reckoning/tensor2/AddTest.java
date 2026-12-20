package io.teknek.reckoning.tensor2;

import io.teknek.reckoning.tensor.TensorShape;
import io.teknek.reckoning.tensor.TensorTestSupport;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class AddTest {
    @Test
    void broadcastsTrailingVectorAcrossMatrix() {
        try (TensorRef left = TensorRef.owned(TensorTestSupport.tensorOf(2, 2,
                     2, 8,
                     3, 4));
             TensorRef right = TensorRef.owned(TensorTestSupport.tensorOf(TensorShape.of(2),
                     1, -2));
             TensorRef result = new Lighter().add(left, right)) {
            assertArrayEquals(new int[] {2, 2}, result.shape().shapeArray());
            assertEquals(3.0f, result.get(0, 0));
            assertEquals(6.0f, result.get(0, 1));
            assertEquals(4.0f, result.get(1, 0));
            assertEquals(2.0f, result.get(1, 1));
        }
    }

    @Test
    void panamaAddsRankFourTensorWithUnsqueezedView() {
        Lighter lighter = new Lighter();
        try (TensorRef left = TensorRef.owned(TensorTestSupport.tensorOf(TensorShape.of(1, 2, 3, 4),
                     1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                     13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24));
             TensorRef right = TensorRef.owned(TensorTestSupport.tensorOf(TensorShape.of(3, 4),
                     1, 2, 3, 4,
                     5, 6, 7, 8,
                     9, 10, 11, 12));
             TensorRef first = lighter.view(new UnsqueezeView().source(right).dimension(0));
             TensorRef broadcastRight = lighter.view(new UnsqueezeView().source(first).dimension(0));
             TensorRef result = lighter.add(left, broadcastRight)) {
            assertArrayEquals(new int[] {1, 2, 3, 4}, result.shape().shapeArray());
            assertEquals(2.0f, result.get(0, 0, 0, 0));
            assertEquals(4.0f, result.get(0, 0, 0, 1));
            assertEquals(36.0f, result.get(0, 1, 2, 3));
        }
    }

    @Test
    void rejectsIncompatibleShapes() {
        try (TensorRef left = TensorRef.owned(TensorTestSupport.tensorOf(2, 2,
                     2, 8,
                     3, 4));
             TensorRef right = TensorRef.owned(TensorTestSupport.tensorOf(TensorShape.of(3),
                     1, 2, 3))) {
            assertThrows(IllegalArgumentException.class, () -> new Lighter().add(left, right));
        }
    }
}
