package io.teknek.reckoning.tensor2;

import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.AbstractTensor;
import io.teknek.reckoning.tensor.TensorDisplayUtil;
import io.teknek.reckoning.tensor.TensorShape;
import io.teknek.reckoning.tensor.impl.FloatBufferTensor;
import io.teknek.reckoning.tensor.impl.Q4ByteBufferTensor;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.lang.foreign.ValueLayout;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class NativeOpsBatchDotProductTest {
    @Test
    void nativeScaleF32ScalesRequestedWindow() {
        AbstractTensor target = new FloatBufferTensor(TensorShape.of(2, 5));
        fillSequential(target);

        assertTrue(new NativeOps().scale(2.0f, TensorRef.borrowed(target), 1, 3).isRight());

        assertEquals("[0][0]=  1.0000 [0][1]=  4.0000 [0][2]=  6.0000 [0][3]=  8.0000 [0][4]=  5.0000 \n"
                + "[1][0]=  6.0000 [1][1]= 14.0000 [1][2]= 16.0000 [1][3]= 18.0000 [1][4]= 10.0000",
                TensorDisplayUtil.pretty2dDisplayAll(target).trim());
    }

    @Test
    void nativeBatchDotProductMatchesNaiveWithInputRowOffset() {
        Allocator allocator = new Allocator();
        TensorRef a = allocator.allocate(DType.F32, TensorShape.of(8, 16));
        TensorRef b = allocator.allocate(DType.F32, TensorShape.of(6, 16));
        TensorRef expected = allocator.allocate(DType.F32, TensorShape.of(3, 7));
        TensorRef actual = allocator.allocate(DType.F32, TensorShape.of(3, 7));
        fill(a, 3);
        fill(b, 11);

        BatchDotProduct expectedOp = operation(expected, a, b);
        BatchDotProduct actualOp = operation(actual, a, b);

        assertTrue(new NaiveOps().batchDotProduct(expectedOp).isRight());
        assertTrue(new NativeOps().batchDotProduct(actualOp).isRight());
        assertClose(expected, actual);
    }

    @Test
    void nativeBf16DotProductRowsHonorsLogicalOffsets() {
        Allocator allocator = new Allocator();
        TensorRef expectedInput = allocator.allocate(DType.BF16, TensorShape.of(1, 4));
        TensorRef expectedWeights = allocator.allocate(DType.BF16, TensorShape.of(23, 4));
        TensorRef expectedOutput = allocator.allocate(DType.F32, TensorShape.of(1, 24));
        TensorRef actualInput = allocator.allocate(DType.BF16, TensorShape.of(1, 4));
        TensorRef actualWeights = allocator.allocate(DType.BF16, TensorShape.of(23, 4));
        TensorRef actualOutput = allocator.allocate(DType.F32, TensorShape.of(1, 24));
        TensorRef actualRowOutput = allocator.allocate(DType.F32, TensorShape.of(1, 24));
        try {
            fillModel(expectedInput, 21);
            fillModel(expectedWeights, 38);
            fillModel(actualInput, 21);
            fillModel(actualWeights, 38);

            int inputBits = expectedInput.memorySegment().get(ValueLayout.JAVA_SHORT_UNALIGNED,
                    expectedInput.memorySegmentOffset(expectedInput.shape().getOffset(0, 3))) & 0xffff;
            int weightBits = expectedWeights.memorySegment().get(ValueLayout.JAVA_SHORT_UNALIGNED,
                    expectedWeights.memorySegmentOffset(expectedWeights.shape().getOffset(1, 3))) & 0xffff;
            assertEquals(expectedInput.get(0, 3), Float.intBitsToFloat(inputBits << 16));
            assertEquals(expectedWeights.get(1, 3), Float.intBitsToFloat(weightBits << 16));

            new NaiveOps().dotProductRows(expectedOutput, expectedInput, expectedWeights,
                    3, 1, 1, 22, 0);
            assertTrue(new NativeOps().dotProductRows(actualOutput, actualInput, actualWeights,
                    3, 3, 1, 1, 22, 0).isRight());

            assertEquals(expectedOutput.get(0, 0), actualOutput.get(0, 0), 0.08f);
            BatchDotProduct rowOperation = new BatchDotProduct()
                    .result(actualRowOutput).a(actualInput).b(actualWeights)
                    .aColumnOffset(3).bColumnOffset(3).columnLength(1)
                    .resultRowOffset(-1).bRowOffset(1).rowChunkSize(22).kernel(GemmKernel.ROW)
                    .threading(Threading.PROVIDER);
            assertTrue(new NativeOps().batchDotProduct(rowOperation).isRight());
            assertEquals(expectedOutput.get(0, 1), actualRowOutput.get(0, 1), 0.08f);
            assertEquals(expectedOutput.get(0, 0), actualRowOutput.get(0, 0), 0.08f);
        } finally {
            expectedInput.close();
            expectedWeights.close();
            expectedOutput.close();
            actualInput.close();
            actualWeights.close();
            actualOutput.close();
            actualRowOutput.close();
        }
    }

    @Test
    void nativeChunkedBf16Q4MatchesNaive() {
        Assumptions.assumeTrue(NativeOps.isAvailable(), "native tensor2 unavailable");
        Lighter expected = new Lighter(new io.dropwizard.metrics5.MetricRegistry(),
                Map.of(TensorProviderKind.NAIVE, new NaiveOps()));
        Lighter actual = new Lighter(new io.dropwizard.metrics5.MetricRegistry(),
                Map.of(TensorProviderKind.SIMD, new NativeOps()));
        FloatBufferTensor denseWeights = new FloatBufferTensor(TensorShape.of(128, 64));
        for (int row = 0; row < 128; row++) {
            for (int column = 0; column < 64; column++) {
                denseWeights.set(((row * 13 + column * 19) % 251 - 125) / 96.0f, row, column);
            }
        }
        Q4ByteBufferTensor q4Weights = new Q4ByteBufferTensor(denseWeights);
        try (TensorRef expectedInput = expected.allocate(DType.BF16, TensorShape.of(2, 64));
             TensorRef expectedOutput = expected.allocate(DType.F32, TensorShape.of(2, 128));
             TensorRef actualInput = actual.allocate(DType.BF16, TensorShape.of(2, 64));
             TensorRef actualOutput = actual.allocate(DType.F32, TensorShape.of(2, 128));
             TensorRef expectedWeights = TensorRef.borrowed(q4Weights);
             TensorRef actualWeights = TensorRef.borrowed(q4Weights)) {
            fillModel(expectedInput, 17);
            fillModel(actualInput, 17);
            BatchDotProduct expectedOperation = new BatchDotProduct()
                    .result(expectedOutput).a(expectedInput).b(expectedWeights)
                    .aColumnOffset(0).bColumnOffset(0).columnLength(64)
                    .bRowOffset(0).rowChunkSize(128).resultRowOffset(0).kernel(GemmKernel.BATCH);
            BatchDotProduct actualOperation = new BatchDotProduct()
                    .result(actualOutput).a(actualInput).b(actualWeights)
                    .aColumnOffset(0).bColumnOffset(0).columnLength(64)
                    .bRowOffset(0).rowChunkSize(128).resultRowOffset(0)
                    .kernel(GemmKernel.CHUNK).threading(Threading.NONE);
            expected.batchDotProduct(expectedOperation);
            actual.batchDotProduct(actualOperation);
            for (int row = 0; row < 2; row++) {
                for (int column = 0; column < 128; column++) {
                    assertEquals(expectedOutput.get(row, column), actualOutput.get(row, column), 0.30f,
                            "row=" + row + " column=" + column);
                }
            }
        } finally {
            denseWeights.close();
        }
    }

    private static BatchDotProduct operation(TensorRef result, TensorRef a, TensorRef b) {
        return new BatchDotProduct()
                .result(result)
                .a(a)
                .b(b)
                .aRowOffset(4)
                .aColumnOffset(2)
                .bColumnOffset(1)
                .columnLength(11)
                .resultRowOffset(1)
                .bRowOffset(1)
                .rowChunkSize(5);
    }

    private static void fill(TensorRef tensor, int seed) {
        for (int row = 0; row < tensor.shape().first(); row++) {
            for (int column = 0; column < tensor.shape().last(); column++) {
                tensor.underlying().set(((row * 13 + column * 7 + seed) % 41 - 20) / 8.0f, row, column);
            }
        }
    }

    private static void fillModel(TensorRef tensor, int seed) {
        for (int row = 0; row < tensor.shape().first(); row++) {
            for (int column = 0; column < tensor.shape().last(); column++) {
                tensor.underlying().set(((row * 17 + column * 31 + seed) % 257 - 128) / 64.0f, row, column);
            }
        }
    }

    private static void fillSequential(TensorRef tensor) {
        float value = 1.0f;
        for (int row = 0; row < tensor.shape().first(); row++) {
            for (int column = 0; column < tensor.shape().last(); column++) {
                tensor.underlying().set(value++, row, column);
            }
        }
    }

    private static void fillSequential(AbstractTensor tensor) {
        float value = 1.0f;
        for (int row = 0; row < tensor.shape().first(); row++) {
            for (int column = 0; column < tensor.shape().last(); column++) {
                tensor.set(value++, row, column);
            }
        }
    }

    private static void assertClose(TensorRef expected, TensorRef actual) {
        assertEquals(expected.shape(), actual.shape());
        for (int row = 0; row < expected.shape().first(); row++) {
            for (int column = 0; column < expected.shape().last(); column++) {
                assertEquals(expected.underlying().get(row, column), actual.underlying().get(row, column), 0.0001f,
                        "row=" + row + " column=" + column);
            }
        }
    }
}
