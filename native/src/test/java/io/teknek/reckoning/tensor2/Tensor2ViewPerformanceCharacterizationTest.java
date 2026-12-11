package io.teknek.reckoning.tensor2;

import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Characterizes the cost of using row-strided BF16 Q/K head views instead of contiguous operands.
 * This reports measurements rather than enforcing a performance threshold, which is machine- and
 * provider-dependent.
 */
@Tag("large-model")
class Tensor2ViewPerformanceCharacterizationTest {
    private static final int SEQUENCE = 64;
    private static final int QUERY_HEADS = 8;
    private static final int KV_HEADS = 2;
    private static final int HEAD_SIZE = 256;
    private static final int WARMUPS = 3;
    private static final int SAMPLE_COUNT = 9;

    private enum OperandLayout {
        DENSE_DENSE(false, false),
        VIEW_DENSE(true, false),
        DENSE_VIEW(false, true),
        VIEW_VIEW(true, true);

        private final boolean queryView;
        private final boolean keyView;

        OperandLayout(boolean queryView, boolean keyView) {
            this.queryView = queryView;
            this.keyView = keyView;
        }
    }

    private enum ExecutionPath {
        PROVIDER_ROW,
        LIGHTER_DEFAULT,
        LIGHTER_TILED
    }

    private record Provider(String name, TensorProviderKind kind, TensorOps operations) {
        @Override
        public String toString() {
            return name;
        }
    }

    private record LayoutMeasurement(OperandLayout layout, ExecutionPath path, BatchDotProduct operation) {
    }

    @ParameterizedTest(name = "{0} BF16 QK dot view characterization")
    @MethodSource("providers")
    void comparesDenseAndRowStridedHeadOperands(Provider provider) throws Exception {
        int queryWidth = QUERY_HEADS * HEAD_SIZE;
        int keyValueWidth = KV_HEADS * HEAD_SIZE;
        int fusedWidth = queryWidth + 2 * keyValueWidth;
        int queryHead = 3;
        int keyHead = 1;

        String oldTimingSetting = System.getProperty("reckoning.tensor2.timing.csv");
        System.setProperty("reckoning.tensor2.timing.csv", "false");
        try {
            characterize(provider, queryWidth, keyValueWidth, fusedWidth, queryHead, keyHead);
        } finally {
            if (oldTimingSetting == null) {
                System.clearProperty("reckoning.tensor2.timing.csv");
            } else {
                System.setProperty("reckoning.tensor2.timing.csv", oldTimingSetting);
            }
            if (provider.operations() instanceof AutoCloseable closeable) {
                closeable.close();
            }
        }
    }

    private static void characterize(Provider provider, int queryWidth, int keyValueWidth, int fusedWidth,
            int queryHead, int keyHead) {
        Lighter storage = new Lighter(new io.dropwizard.metrics5.MetricRegistry());
        Lighter lighter = new Lighter(new io.dropwizard.metrics5.MetricRegistry(),
                java.util.Map.of(provider.kind(), provider.operations()));
        try (TensorRef fused = storage.allocate(DType.BF16, TensorShape.of(SEQUENCE, fusedWidth))) {
            fillFused(fused);
            try (TensorRef queryRows = storage.view(new RowView().source(fused)
                         .columnOffset(0).columnLength(queryWidth));
                 TensorRef queryHeads = storage.view(new ReshapeView().source(queryRows)
                         .shape(TensorShape.of(1, SEQUENCE, QUERY_HEADS, HEAD_SIZE)));
                 TensorRef queryMajor = storage.view(new TransposeView().source(queryHeads).dimensions(1, 2));
                 TensorRef queryView = queryMajor.slice(0, queryHead);
                 TensorRef keyRows = storage.view(new RowView().source(fused)
                         .columnOffset(queryWidth).columnLength(keyValueWidth));
                 TensorRef keyHeads = storage.view(new ReshapeView().source(keyRows)
                         .shape(TensorShape.of(1, SEQUENCE, KV_HEADS, HEAD_SIZE)));
                 TensorRef keyMajor = storage.view(new TransposeView().source(keyHeads).dimensions(1, 2));
                 TensorRef keyView = keyMajor.slice(0, keyHead);
                 TensorRef denseQuery = denseCopy(storage, queryView);
                 TensorRef denseKey = denseCopy(storage, keyView);
                 TensorRef result = storage.allocate(DType.F32, TensorShape.of(SEQUENCE, SEQUENCE))) {

                assertEquals(fusedWidth, queryView.stride());
                assertEquals(fusedWidth, keyView.stride());
                List<LayoutMeasurement> measurements = new ArrayList<>();
                for (ExecutionPath path : ExecutionPath.values()) {
                    for (OperandLayout layout : OperandLayout.values()) {
                        TensorRef a = layout.queryView ? queryView : denseQuery;
                        TensorRef b = layout.keyView ? keyView : denseKey;
                        BatchDotProduct operation = operation(path, result, a, b);
                        measurements.add(new LayoutMeasurement(layout, path, operation));
                    }
                }

                java.util.Map<ExecutionPath, float[][]> expectedByPath = new java.util.EnumMap<>(ExecutionPath.class);
                for (ExecutionPath path : ExecutionPath.values()) {
                    LayoutMeasurement baseline = measurement(measurements, path, OperandLayout.DENSE_DENSE);
                    run(provider, lighter, baseline);
                    expectedByPath.put(path, capture(result));
                }
                for (LayoutMeasurement measurement : measurements) {
                    run(provider, lighter, measurement);
                    assertMatches(expectedByPath.get(measurement.path()), result,
                            provider + " " + measurement.path() + " " + measurement.layout());
                }

                for (int warmup = 0; warmup < WARMUPS; warmup++) {
                    for (LayoutMeasurement measurement : measurements) {
                        run(provider, lighter, measurement);
                    }
                }
                long[][] samples = new long[measurements.size()][SAMPLE_COUNT];
                for (int sample = 0; sample < SAMPLE_COUNT; sample++) {
                    for (int position = 0; position < measurements.size(); position++) {
                        int index = (position + sample) % measurements.size();
                        long start = System.nanoTime();
                        run(provider, lighter, measurements.get(index));
                        samples[index][sample] = System.nanoTime() - start;
                    }
                }

                long[] medians = new long[measurements.size()];
                long[] minima = new long[measurements.size()];
                long[] maxima = new long[measurements.size()];
                for (int index = 0; index < measurements.size(); index++) {
                    Arrays.sort(samples[index]);
                    minima[index] = samples[index][0];
                    medians[index] = samples[index][samples[index].length / 2];
                    maxima[index] = samples[index][samples[index].length - 1];
                }
                for (int index = 0; index < measurements.size(); index++) {
                    LayoutMeasurement measurement = measurements.get(index);
                    int baselineIndex = measurements.indexOf(
                            measurement(measurements, measurement.path(), OperandLayout.DENSE_DENSE));
                    long baselineMedian = medians[baselineIndex];
                    assertTrue(baselineMedian > 0L, "baseline measurement must be nonzero");
                    double ratio = (double) medians[index] / baselineMedian;
                    System.out.printf(java.util.Locale.ROOT,
                            "[tensor2-view-performance] provider=%s path=%s sequence=%d head_size=%d fused_width=%d "
                                    + "layout=%s samples=%d warmups=%d min_us=%.3f median_us=%.3f max_us=%.3f "
                                    + "ratio_to_dense=%.3f%n",
                            provider.name(), measurement.path(), SEQUENCE, HEAD_SIZE, fusedWidth,
                            measurement.layout(), SAMPLE_COUNT, WARMUPS, minima[index] / 1_000.0,
                            medians[index] / 1_000.0,
                            maxima[index] / 1_000.0, ratio);
                }
            }
        }
    }

    private static BatchDotProduct operation(ExecutionPath path, TensorRef result, TensorRef a, TensorRef b) {
        BatchDotProduct operation = new BatchDotProduct().result(result).a(a).b(b)
                .columnLength(HEAD_SIZE).bRowOffset(0).rowChunkSize(SEQUENCE);
        return switch (path) {
            case PROVIDER_ROW -> operation.kernel(GemmKernel.ROW).threading(Threading.NONE);
            case LIGHTER_DEFAULT -> operation.kernel(GemmKernel.BATCH).threading(Threading.NONE);
            // The default 256-row tile yields one provider-threaded tile at this sequence length.
            case LIGHTER_TILED -> operation.kernel(GemmKernel.TILED).threading(Threading.PROVIDER);
        };
    }

    private static LayoutMeasurement measurement(List<LayoutMeasurement> measurements, ExecutionPath path,
            OperandLayout layout) {
        return measurements.stream().filter(candidate -> candidate.path() == path && candidate.layout() == layout)
                .findFirst().orElseThrow();
    }

    private static void run(Provider provider, Lighter lighter, LayoutMeasurement measurement) {
        if (measurement.path() == ExecutionPath.PROVIDER_ROW) {
            var outcome = provider.operations().batchDotProduct(measurement.operation());
            assertTrue(outcome.isRight(), provider + " must consume "
                    + measurement.operation().a().isView() + "/" + measurement.operation().b().isView()
                    + " view operands directly");
        } else {
            lighter.batchDotProduct(measurement.operation());
        }
    }

    private static TensorRef denseCopy(Lighter lighter, TensorRef source) {
        TensorRef copy = lighter.allocate(source.dType(), source.shape());
        lighter.copy(source, 0, copy, 0, Math.toIntExact(source.shape().size()));
        return copy;
    }

    private static float[][] capture(TensorRef tensor) {
        float[][] values = new float[tensor.shape().first()][tensor.shape().last()];
        for (int row = 0; row < tensor.shape().first(); row++) {
            for (int column = 0; column < tensor.shape().last(); column++) {
                values[row][column] = tensor.get(row, column);
            }
        }
        return values;
    }

    private static void assertMatches(float[][] expected, TensorRef actual, String label) {
        for (int row = 0; row < actual.shape().first(); row++) {
            for (int column = 0; column < actual.shape().last(); column++) {
                assertEquals(expected[row][column], actual.get(row, column), 0.02f,
                        label + " row=" + row + " column=" + column);
            }
        }
    }

    private static void fillFused(TensorRef tensor) {
        for (int row = 0; row < tensor.shape().first(); row++) {
            for (int column = 0; column < tensor.shape().last(); column++) {
                tensor.set(((row * 131 + column * 17) % 251 - 125) / 128.0f, row, column);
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
