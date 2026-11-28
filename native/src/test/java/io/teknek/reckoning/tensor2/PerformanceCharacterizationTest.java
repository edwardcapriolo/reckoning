package io.teknek.reckoning.tensor2;

import io.dropwizard.metrics5.MetricRegistry;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.Map;
import java.util.Random;
import java.util.stream.Stream;

/**
 * Measures tensor2 projections at dimensions used by the Qwen3 0.6B and 4B models.
 *
 * <p>This is deliberately a performance characterization rather than a correctness test. The
 * fuzzer covers correctness and edge shapes; this test keeps the logical model dimensions while
 * using deterministic synthetic tensors so the kernel strategies can be compared without a model
 * download.</p>
 */
@Tag("large-model")
class PerformanceCharacterizationTest {
    private static final int WARMUPS = 2;
    private static final int REPETITIONS = 8;
    private static final int TILE_SIZE = 256;

    @ParameterizedTest(name = "{0} {1} {2} {3}")
    @MethodSource("modelCases")
    void modelSizedProjection(ModelCase model, OperandMode mode, GemmKernel kernel,
            TensorProviderKind provider) {
        Threading threading = requestedThreading();
        Assumptions.assumeTrue(mode != OperandMode.F32_F32 || kernel != GemmKernel.CHUNK,
                "CHUNK is currently implemented only for Q4 projections");
        Assumptions.assumeTrue(provider != TensorProviderKind.SIMD || NativeOps.isAvailable(),
                "SIMD provider is not available");

        MetricRegistry metrics = new MetricRegistry();
        NativeOps nativeOps = provider == TensorProviderKind.SIMD ? new NativeOps() : null;
        try {
            TensorOps operations = provider == TensorProviderKind.SIMD ? nativeOps : new PanamaOps();
            Lighter lighter = new Lighter(metrics, Map.of(provider, operations));
            if (mode == OperandMode.F32_F32) {
                try (TensorRef input = lighter.allocate(DType.F32,
                             TensorShape.of(model.rows(), model.inputColumns()));
                     TensorRef weights = lighter.allocate(DType.F32,
                             TensorShape.of(model.outputColumns(), model.inputColumns()));
                     TensorRef output = lighter.allocate(DType.F32,
                             TensorShape.of(model.rows(), model.outputColumns()))) {
                    fill(input, model.seed());
                    fill(weights, model.seed() + 17);
                    characterize(lighter, output, input, weights, model, mode, provider, kernel, threading);
                }
                return;
            }

            try (TensorRef denseInput = lighter.allocate(DType.F32,
                         TensorShape.of(model.rows(), model.inputColumns()));
                 TensorRef denseWeights = lighter.allocate(DType.F32,
                         TensorShape.of(model.outputColumns(), model.inputColumns()))) {
                fill(denseInput, model.seed());
                fill(denseWeights, model.seed() + 17);
                Lighter quantizer = new Lighter(new MetricRegistry(),
                        Map.of(TensorProviderKind.PANAMA, new PanamaOps()));
                try (TensorRef input = quantizer.reshape(denseInput, mode.inputType());
                     TensorRef weights = quantizer.reshape(denseWeights, mode.weightType());
                     TensorRef output = lighter.allocate(DType.F32,
                             TensorShape.of(model.rows(), model.outputColumns()))) {
                    characterize(lighter, output, input, weights, model, mode, provider, kernel, threading);
                }
            }
        } finally {
            if (nativeOps != null) nativeOps.close();
        }
    }

    private static void characterize(Lighter lighter, TensorRef output, TensorRef input, TensorRef weights,
            ModelCase model, OperandMode mode, TensorProviderKind provider, GemmKernel kernel, Threading threading) {
        long warmupStart = System.nanoTime();
        for (int i = 0; i < WARMUPS; i++) {
            execute(lighter, output, input, weights, model, kernel, threading);
        }
        long warmupNanos = System.nanoTime() - warmupStart;

        long start = System.nanoTime();
        for (int i = 0; i < REPETITIONS; i++) {
            execute(lighter, output, input, weights, model, kernel, threading);
        }
        long elapsedNanos = System.nanoTime() - start;
        System.out.printf(java.util.Locale.ROOT,
                "[tensor2-performance] provider=%s model=%s projection=%s mode=%s rows=%d input=%d output=%d "
                        + "kernel=%s threading=%s warmup_ms=%.3f mean_ms=%.3f%n",
                provider, model.model(), model.projection(), mode, model.rows(), model.inputColumns(), model.outputColumns(),
                kernel, threading, warmupNanos / 1_000_000.0 / WARMUPS,
                elapsedNanos / 1_000_000.0 / REPETITIONS);
    }

    private static void execute(Lighter lighter, TensorRef output, TensorRef input, TensorRef weights,
            ModelCase model, GemmKernel kernel, Threading threading) {
        if (kernel != GemmKernel.ROW) {
            BatchDotProduct operation = new BatchDotProduct()
                    .result(output).a(input).b(weights)
                    .aColumnOffset(0).bColumnOffset(0).columnLength(model.inputColumns())
                    .resultRowOffset(0).bRowOffset(0).rowChunkSize(model.outputColumns())
                    .kernel(kernel).threading(threading);
            if (kernel == GemmKernel.TILED) operation.tileSize(TILE_SIZE);
            lighter.batchDotProduct(operation);
        } else {
            lighter.dotProductRows(output, input, weights, 0, 0, model.inputColumns(),
                    0, model.outputColumns(), 0);
        }
    }

    private static void fill(TensorRef tensor, int seed) {
        Random random = new Random(seed);
        for (int row = 0; row < tensor.shape().first(); row++) {
            for (int column = 0; column < tensor.shape().last(); column++) {
                tensor.set(random.nextFloat() - 0.5f, row, column);
            }
        }
    }

    static Stream<Arguments> modelCases() {
        return Stream.of(
                model("qwen06b", "mlp_gate_up", 1024, 3072, 11),
                model("qwen06b", "mlp_down", 3072, 1024, 13),
                model("qwen06b", "query", 1024, 2048, 17),
                model("qwen06b", "key_value", 1024, 1024, 19),
                model("qwen4b", "mlp_gate_up", 2560, 9728, 23),
                model("qwen4b", "mlp_down", 9728, 2560, 29),
                model("qwen4b", "query", 2560, 4096, 31),
                model("qwen4b", "key_value", 2560, 1024, 37))
                .flatMap(model -> Stream.of(OperandMode.values())
                        .flatMap(mode -> Stream.of(GemmKernel.values())
                                .flatMap(kernel -> Stream.of(TensorProviderKind.PANAMA, TensorProviderKind.SIMD)
                                        .map(provider -> Arguments.of(model, mode, kernel, provider)))));
    }

    private static ModelCase model(String model, String projection, int inputColumns, int outputColumns,
            int seed) {
        return new ModelCase(model, projection, 1, inputColumns, outputColumns, seed);
    }

    private static Threading requestedThreading() {
        return Threading.PROVIDER;
    }

    private enum OperandMode {
        F32_F32(DType.F32, DType.F32),
        F32_BF16(DType.F32, DType.BF16),
        BF16_BF16(DType.BF16, DType.BF16),
        F32_Q4(DType.F32, DType.Q4),
        I8_Q4(DType.I8, DType.Q4);

        private final DType inputType;
        private final DType weightType;

        OperandMode(DType inputType, DType weightType) {
            this.inputType = inputType;
            this.weightType = weightType;
        }

        DType inputType() {
            return inputType;
        }

        DType weightType() {
            return weightType;
        }
    }

    private record ModelCase(String model, String projection, int rows, int inputColumns, int outputColumns,
            int seed) {
        @Override
        public String toString() {
            return model + " " + projection;
        }
    }
}
