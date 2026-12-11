package io.teknek.reckoning.tensor2;

import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class Tensor2LighterStridedViewTest {
    @ParameterizedTest(name = "reshape+transpose view dtype={0}")
    @MethodSource("supportedDTypes")
    void reshapeAndTransposeViewsPreserveValuesAndParentStorage(DType dType) {
        Lighter lighter = new Lighter();
        TensorShape sourceShape = TensorShape.of(6, 64);
        TensorShape reshapedShape = TensorShape.of(2, 3, 2, 32);
        try (TensorRef dense = lighter.allocate(DType.F32, sourceShape)) {
            fill(dense);
            try (TensorRef source = lighter.reshape(dense, dType);
                 TensorRef reshaped = lighter.view(new ReshapeView().source(source).shape(reshapedShape));
                 TensorRef transposed = lighter.view(new TransposeView().source(reshaped).dimensions(1, 2))) {
                assertEquals(TensorShape.of(2, 2, 3, 32), transposed.shape());
                assertArrayEquals(new int[] {192, 32, 64, 1}, transposed.strides());
                assertSame(source.memorySegment(), transposed.memorySegment());
                assertTrue(reshaped.hasCanonicalQuantizedLayout());
                assertTrue(transposed.hasCanonicalQuantizedLayout());

                TensorRef sourceScale = dType == DType.Q4 ? Q4Layout.scale(source)
                        : dType == DType.I8 ? Q8Layout.scale(source) : null;
                TensorRef transposedScale = dType == DType.Q4 ? Q4Layout.scale(transposed)
                        : dType == DType.I8 ? Q8Layout.scale(transposed) : null;
                if (sourceScale != null) {
                    assertEquals(TensorShape.of(2, 2, 3, 1), transposedScale.shape());
                    for (int batch = 0; batch < 2; batch++) {
                        for (int head = 0; head < 2; head++) {
                            for (int row = 0; row < 3; row++) {
                                assertEquals(sourceScale.get(batch * 3 + row, head),
                                        transposedScale.get(batch, head, row, 0), 0.0f);
                            }
                        }
                    }
                }

                for (int batch = 0; batch < 2; batch++) {
                    for (int head = 0; head < 2; head++) {
                        for (int row = 0; row < 3; row++) {
                            for (int column = 0; column < 32; column++) {
                                assertEquals(source.get(batch * 3 + row, head * 32 + column),
                                        transposed.get(batch, head, row, column), 0.0f,
                                        dType + " batch=" + batch + " head=" + head
                                                + " row=" + row + " column=" + column);
                            }
                        }
                    }
                }

                try (TensorRef copy = lighter.allocate(dType, transposed.shape())) {
                    lighter.copy(transposed, 0, copy, 0, Math.toIntExact(transposed.shape().size()));
                    for (int batch = 0; batch < 2; batch++) {
                        for (int head = 0; head < 2; head++) {
                            for (int row = 0; row < 3; row++) {
                                for (int column = 0; column < 32; column++) {
                                    assertEquals(transposed.get(batch, head, row, column),
                                            copy.get(batch, head, row, column), 0.0f,
                                            "copied " + dType + " at [" + batch + "," + head + ","
                                                    + row + "," + column + "]");
                                }
                            }
                        }
                    }
                }

                if (dType != DType.Q4) {
                    float replacement = dType == DType.I8
                            ? source.get(1 * 3 + 2, 32 + 7) : 0.125f;
                    transposed.set(replacement, 1, 1, 2, 7);
                    assertEquals(replacement, source.get(1 * 3 + 2, 32 + 7), 0.0f);
                }
            }
        }
    }

    @Test
    void quantizedTransposeOfLastAxisRetainsLogicalValuesButMarksScaleLayoutNonCanonical() {
        Lighter lighter = new Lighter();
        try (TensorRef dense = lighter.allocate(DType.F32, TensorShape.of(2, 64))) {
            fill(dense);
            try (TensorRef q4 = lighter.reshape(dense, DType.Q4);
                 TensorRef transposed = lighter.view(new TransposeView().source(q4).dimensions(0, 1))) {
                assertEquals(TensorShape.of(64, 2), transposed.shape());
                assertFalse(transposed.hasCanonicalQuantizedLayout());
                assertNull(Q4Layout.scale(transposed));
                for (int row = 0; row < 64; row++) {
                    for (int column = 0; column < 2; column++) {
                        assertEquals(q4.get(column, row), transposed.get(row, column), 0.0f);
                    }
                }
            }
        }
    }

    @Test
    void sliceOfTransposedViewRetainsOffsetsAndRowStrideForSingletonRows() {
        Lighter lighter = new Lighter();
        try (TensorRef source = lighter.allocate(DType.F32, TensorShape.of(1, 2, 3))) {
            for (int column = 0; column < 3; column++) {
                source.set(column, 0, 1, column);
            }
            try (TensorRef transposed = lighter.view(new TransposeView().source(source).dimensions(0, 1));
                 TensorRef row = transposed.slice(1)) {
                assertEquals(TensorShape.of(1, 3), row.shape());
                assertEquals(6, row.stride());
                for (int column = 0; column < 3; column++) {
                    assertEquals(column, row.get(0, column), 0.0f);
                    assertEquals(source.memorySegmentOffset(3 + column), row.memorySegmentOffset(column));
                }
            }
        }
    }

    @Test
    void sparkStyleQkvColumnViewReshapesAndSwapsSequenceAndHeadWithRowStride() {
        Lighter lighter = new Lighter();
        int batch = 2;
        int sequence = 3;
        int numQueryHeads = 8;
        int keyValueHeads = 2;
        int headSize = 256;
        int queryWidth = numQueryHeads * headSize;
        int keyValueWidth = keyValueHeads * headSize;
        int keyOffset = queryWidth;
        int fusedWidth = queryWidth + 2 * keyValueWidth;
        try (TensorRef fused = lighter.allocate(DType.BF16,
                     TensorShape.of(batch * sequence, fusedWidth))) {
            for (int row = 0; row < fused.shape().first(); row++) {
                for (int column = 0; column < fused.shape().last(); column++) {
                    fused.set((row * fusedWidth + column) / 64.0f, row, column);
                }
            }
            try (TensorRef keyRows = lighter.view(new RowView().source(fused)
                         .columnOffset(keyOffset).columnLength(keyValueWidth));
                 TensorRef keyHeads = lighter.view(new ReshapeView().source(keyRows)
                         .shape(TensorShape.of(batch, sequence, keyValueHeads, headSize)));
                 TensorRef headMajorKeys = lighter.view(new TransposeView().source(keyHeads)
                         .dimensions(1, 2));
                 TensorRef selectedHead = headMajorKeys.slice(0, 1)) {
                assertEquals(TensorShape.of(sequence, headSize), selectedHead.shape());
                assertArrayEquals(new int[] {fusedWidth, 1}, selectedHead.strides());
                assertEquals(fusedWidth, selectedHead.stride());
                for (int row = 0; row < sequence; row++) {
                    for (int column = 0; column < headSize; column++) {
                        assertEquals(fused.get(row, keyOffset + headSize + column),
                                selectedHead.get(row, column), 0.0f,
                                "row=" + row + " column=" + column);
                    }
                }
            }
        }
    }

    @Test
    void panamaBatchDotProductReadsSparkStyleTransposedBf16HeadViews() {
        Lighter lighter = new Lighter();
        int batch = 1;
        int sequence = 3;
        int queryHeads = 4;
        int keyValueHeads = 2;
        int headSize = 32;
        int queryWidth = queryHeads * headSize;
        int keyValueWidth = keyValueHeads * headSize;
        int keyOffset = queryWidth;
        int fusedWidth = queryWidth + 2 * keyValueWidth;
        try (TensorRef fused = lighter.allocate(DType.BF16,
                     TensorShape.of(batch * sequence, fusedWidth))) {
            for (int row = 0; row < fused.shape().first(); row++) {
                for (int column = 0; column < fused.shape().last(); column++) {
                    fused.set(((row * 13 + column * 7) % 67 - 33) / 32.0f, row, column);
                }
            }
            try (TensorRef queryRows = lighter.view(new RowView().source(fused)
                         .columnOffset(0).columnLength(queryWidth));
                 TensorRef queryHeadView = lighter.view(new ReshapeView().source(queryRows)
                         .shape(TensorShape.of(batch, sequence, queryHeads, headSize)));
                 TensorRef headMajorQueries = lighter.view(new TransposeView().source(queryHeadView)
                         .dimensions(1, 2));
                 TensorRef query = headMajorQueries.slice(0, 1);
                 TensorRef keyRows = lighter.view(new RowView().source(fused)
                         .columnOffset(keyOffset).columnLength(keyValueWidth));
                 TensorRef keyHeads = lighter.view(new ReshapeView().source(keyRows)
                         .shape(TensorShape.of(batch, sequence, keyValueHeads, headSize)));
                 TensorRef headMajorKeys = lighter.view(new TransposeView().source(keyHeads)
                         .dimensions(1, 2));
                 TensorRef keys = headMajorKeys.slice(0, 0);
                 TensorRef scores = lighter.allocate(DType.F32, TensorShape.of(sequence, sequence))) {
                lighter.batchDotProduct(new BatchDotProduct()
                        .result(scores).a(query).b(keys)
                        .aColumnOffset(0).bColumnOffset(0).columnLength(headSize)
                        .resultRowOffset(0).bRowOffset(0).rowChunkSize(sequence));

                for (int queryPosition = 0; queryPosition < sequence; queryPosition++) {
                    for (int keyPosition = 0; keyPosition < sequence; keyPosition++) {
                        float expected = 0.0f;
                        for (int dimension = 0; dimension < headSize; dimension++) {
                            expected += fused.get(queryPosition, headSize + dimension)
                                    * fused.get(keyPosition, keyOffset + dimension);
                        }
                        assertEquals(expected, scores.get(queryPosition, keyPosition), 0.02f,
                                "query=" + queryPosition + " key=" + keyPosition);
                    }
                }
            }
        }
    }

    @Test
    void reshapeViewRejectsIncompatibleNonContiguousSubspaces() {
        Lighter lighter = new Lighter();
        try (TensorRef source = lighter.allocate(DType.F32, TensorShape.of(2, 3, 4));
             TensorRef transposed = lighter.view(new TransposeView().source(source).dimensions(0, 1))) {
            assertThrows(IllegalArgumentException.class,
                    () -> lighter.view(new ReshapeView().source(transposed).shape(TensorShape.of(6, 4))));
        }
    }

    static Stream<Arguments> supportedDTypes() {
        return List.of(DType.F32, DType.F16, DType.BF16, DType.I8, DType.Q4).stream()
                .map(Arguments::of);
    }

    private static void fill(TensorRef tensor) {
        for (int first = 0; first < tensor.shape().dim(0); first++) {
            for (int second = 0; second < tensor.shape().dim(1); second++) {
                tensor.set(((first * 37 + second * 3) % 127 - 63) / 32.0f, first, second);
            }
        }
    }
}
