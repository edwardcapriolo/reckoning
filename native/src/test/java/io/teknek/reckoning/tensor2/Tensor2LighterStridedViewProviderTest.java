package io.teknek.reckoning.tensor2;

import io.dropwizard.metrics5.MetricRegistry;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class Tensor2LighterStridedViewProviderTest {
    private record Provider(String name, TensorProviderKind kind, TensorOps operations) {
        @Override
        public String toString() {
            return name;
        }
    }

    @ParameterizedTest(name = "{0} consumes Spark-shaped BF16 transposed Q/K views")
    @MethodSource("providers")
    void dotProductsHonorTheParentRowStride(Provider provider) {
        Lighter lighter = new Lighter(new MetricRegistry(), Map.of(provider.kind(), provider.operations()));
        int sequence = 3;
        int queryHeadCount = 8;
        int keyValueHeads = 2;
        int headSize = 256;
        int queryWidth = queryHeadCount * headSize;
        int keyValueWidth = keyValueHeads * headSize;
        int keyOffset = queryWidth;
        int fusedWidth = queryWidth + 2 * keyValueWidth;
        Lighter oracle = new Lighter(new MetricRegistry(), Map.of(TensorProviderKind.NAIVE, new NaiveOps()));
        try (TensorRef fused = lighter.allocate(DType.BF16, TensorShape.of(sequence, fusedWidth))) {
            for (int row = 0; row < sequence; row++) {
                for (int column = 0; column < fusedWidth; column++) {
                    fused.set(((row * 13 + column * 7) % 67 - 33) / 32.0f, row, column);
                }
            }
            try (TensorRef queryRows = lighter.view(new RowView().source(fused)
                         .columnOffset(0).columnLength(queryWidth));
                 TensorRef queryHeadView = lighter.view(new ReshapeView().source(queryRows)
                         .shape(TensorShape.of(1, sequence, queryHeadCount, headSize)));
                 TensorRef headMajorQueries = lighter.view(new TransposeView().source(queryHeadView)
                         .dimensions(1, 2));
                 TensorRef query = headMajorQueries.slice(0, 1);
                 TensorRef keyRows = lighter.view(new RowView().source(fused)
                         .columnOffset(keyOffset).columnLength(keyValueWidth));
                 TensorRef keyHeads = lighter.view(new ReshapeView().source(keyRows)
                         .shape(TensorShape.of(1, sequence, keyValueHeads, headSize)));
                  TensorRef headMajorKeys = lighter.view(new TransposeView().source(keyHeads)
                          .dimensions(1, 2));
                  TensorRef keys = headMajorKeys.slice(0, 0);
                  TensorRef scores = lighter.allocate(DType.F32, TensorShape.of(sequence, sequence));
                  TensorRef expectedScores = oracle.allocate(DType.F32, TensorShape.of(sequence, sequence))) {
                assertEquals(fusedWidth, query.stride());
                assertEquals(fusedWidth, keys.stride());
                BatchDotProduct operation = new BatchDotProduct()
                        .result(scores).a(query).b(keys)
                        .aColumnOffset(0).bColumnOffset(0).columnLength(headSize)
                        .resultRowOffset(0).bRowOffset(0).rowChunkSize(sequence)
                        .kernel(GemmKernel.ROW).threading(Threading.NONE);
                oracle.batchDotProduct(new BatchDotProduct()
                        .result(expectedScores).a(query).b(keys)
                        .aColumnOffset(0).bColumnOffset(0).columnLength(headSize)
                        .resultRowOffset(0).bRowOffset(0).rowChunkSize(sequence)
                        .kernel(GemmKernel.ROW).threading(Threading.NONE));
                lighter.batchDotProduct(operation);

                for (int queryPosition = 0; queryPosition < sequence; queryPosition++) {
                    for (int keyPosition = 0; keyPosition < sequence; keyPosition++) {
                        float expected = 0.0f;
                        for (int dimension = 0; dimension < headSize; dimension++) {
                            expected += fused.get(queryPosition, headSize + dimension)
                                    * fused.get(keyPosition, keyOffset + dimension);
                        }
                        assertEquals(expected, scores.get(queryPosition, keyPosition), 0.02f,
                                provider + " query=" + queryPosition + " key=" + keyPosition);
                        assertEquals(expectedScores.get(queryPosition, keyPosition),
                                scores.get(queryPosition, keyPosition), 0.02f,
                                provider + " vs NAIVE query=" + queryPosition + " key=" + keyPosition);
                    }
                }
            }
        }
    }

    @ParameterizedTest(name = "{0} rejects column-strided matrix input")
    @MethodSource("providers")
    void providerRejectsAViewItCannotReadAsContiguousColumns(Provider provider) {
        Lighter lighter = new Lighter(new MetricRegistry());
        try (TensorRef source = lighter.allocate(DType.F32, TensorShape.of(2, 3));
             TensorRef transposed = lighter.view(new TransposeView().source(source).dimensions(0, 1));
             TensorRef input = lighter.allocate(DType.F32, TensorShape.of(1, 2));
             TensorRef result = lighter.allocate(DType.F32, TensorShape.of(1, 3))) {
            var outcome = provider.operations().batchDotProduct(new BatchDotProduct()
                    .result(result).a(input).b(transposed)
                    .columnLength(2).rowChunkSize(3));
            assertTrue(outcome.isLeft(), provider + " must reject a non-unit final-dimension stride");
        }
    }

    @ParameterizedTest(name = "{0} consumes a row-strided Q4 view and its scale view")
    @MethodSource("providers")
    void q4BatchDotProductPreservesTransposedBlockScaleMapping(Provider provider) {
        MetricRegistry metrics = new MetricRegistry();
        Lighter storage = new Lighter(metrics);
        Lighter compute = new Lighter(metrics, Map.of(provider.kind(), provider.operations()));
        try (TensorRef dense = storage.allocate(DType.F32, TensorShape.of(6, 64))) {
            for (int row = 0; row < dense.shape().first(); row++) {
                for (int column = 0; column < dense.shape().last(); column++) {
                    dense.set(((row * 31 + column * 5) % 113 - 56) / 40.0f, row, column);
                }
            }
            try (TensorRef packedWeights = storage.reshape(dense, DType.Q4);
                 TensorRef weights = storage.view(new ReshapeView().source(packedWeights)
                         .shape(TensorShape.of(2, 3, 64)));
                  TensorRef transposed = storage.view(new TransposeView().source(weights).dimensions(0, 1));
                  TensorRef selectedSequence = transposed.slice(1);
                  TensorRef input = storage.allocate(DType.F32, TensorShape.of(1, 64));
                  TensorRef output = storage.allocate(DType.F32, TensorShape.of(1, 2))) {
                for (int column = 0; column < 64; column++) {
                    input.set((column % 19 - 9) / 11.0f, 0, column);
                }
                TensorRef scales = Q4Layout.scale(selectedSequence);
                assertEquals(TensorShape.of(2, 2), scales.shape());
                assertEquals(192, selectedSequence.stride());
                assertEquals(6, scales.stride());

                compute.batchDotProduct(new BatchDotProduct()
                        .result(output).a(input).b(selectedSequence)
                        .aColumnOffset(0).bColumnOffset(0).columnLength(64)
                        .resultRowOffset(0).bRowOffset(0).rowChunkSize(2));

                for (int row = 0; row < 2; row++) {
                    float expected = 0.0f;
                    for (int column = 0; column < 64; column++) {
                        expected += input.get(0, column) * selectedSequence.get(row, column);
                    }
                    assertEquals(expected, output.get(0, row), 0.02f,
                            provider + " Q4 row=" + row);
                }
            }
        }
    }

    static Stream<Arguments> providers() {
        Stream.Builder<Arguments> providers = Stream.builder();
        providers.add(Arguments.of(new Provider("PANAMA", TensorProviderKind.PANAMA, new PanamaOps())));
        if (NativeOps.isAvailable()) {
            providers.add(Arguments.of(new Provider("SIMD", TensorProviderKind.SIMD, new NativeOps())));
        }
        return providers.build();
    }
}
