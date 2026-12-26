package io.teknek.reckoning.tensor2;

import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.impl.FloatBufferTensor;
import io.teknek.reckoning.tensor.impl.Q4ByteBufferTensor;
import io.teknek.reckoning.tensor.impl.Q8ByteBufferTensor;
import io.teknek.reckoning.tensor.TensorShape;
import io.teknek.reckoning.tensor.operations.gpunative.GpuBufferAllocator;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.params.provider.Arguments;

import java.util.List;
import java.util.Map;
import java.util.Arrays;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

@Tensor2PerformanceCase
final class BatchDotProductTestSupport {
    static void batchDotProductMatchesNaiveLighter(BatchDotProductFuzzCases.Case c, Candidate candidate, GemmKernel kernel) {
        Lighter expected = naiveOnly();
        Lighter actual = candidate.lighter();
        TensorRef expectedA = expected.allocate(DType.F32, TensorShape.of(c.aRows(), c.aColumns()));
        TensorRef expectedB = expected.allocate(DType.F32, TensorShape.of(c.bRows(), c.bColumns()));
        TensorRef expectedResult = expected.allocate(DType.F32, TensorShape.of(c.resultRows(), c.resultColumns()));
        TensorRef actualA = actual.allocate(DType.F32, TensorShape.of(c.aRows(), c.aColumns()));
        TensorRef actualB = actual.allocate(DType.F32, TensorShape.of(c.bRows(), c.bColumns()));
        TensorRef actualResult = actual.allocate(DType.F32, TensorShape.of(c.resultRows(), c.resultColumns()));

        fill(expectedA, c.seed());
        fill(expectedB, c.seed() + 23);
        fill(actualA, c.seed());
        fill(actualB, c.seed() + 23);

        expected.batchDotProduct(operation(c, expectedResult, expectedA, expectedB, GemmKernel.BATCH));
        actual.batchDotProduct(operation(c, actualResult, actualA, actualB, kernel));

        for (int row = 0; row < c.resultRows(); row++) {
            for (int column = 0; column < c.resultColumns(); column++) {
                assertEquals(expectedResult.underlying().get(row, column), actualResult.underlying().get(row, column),
                        0.01f, c + " row=" + row + " column=" + column);
            }
        }
    }

    static void sharedI8Q4CasesMatchAcrossTensor2Providers(BatchDotProductFuzzCases.Case c, Candidate candidate,
            GemmKernel kernel) {
        Lighter expected = naiveOnly();
        Lighter actual = candidate.lighter();
        long gpuCallsBefore = GpuOps.gpuCalls();
        try (TensorRef expectedA = sharedOperand(expected, DType.I8, c.aRows(), c.aColumns(), c.seed(), false);
             TensorRef expectedB = sharedOperand(expected, DType.Q4, c.bRows(), c.bColumns(), c.seed() + 17, true);
             TensorRef expectedResult = expected.allocate(DType.F32, TensorShape.of(c.resultRows(), c.resultColumns()));
             TensorRef actualA = sharedOperand(actual, DType.I8, c.aRows(), c.aColumns(), c.seed(), false);
             TensorRef actualB = sharedOperand(actual, DType.Q4, c.bRows(), c.bColumns(), c.seed() + 17, true);
             TensorRef actualResult = actual.allocate(DType.F32, TensorShape.of(c.resultRows(), c.resultColumns()))) {
            expected.batchDotProduct(operation(c, expectedResult, expectedA, expectedB, GemmKernel.BATCH));
            actual.batchDotProduct(operation(c, actualResult, actualA, actualB, kernel));
            for (int row = 0; row < c.resultRows(); row++) {
                for (int column = 0; column < c.resultColumns(); column++) {
                    assertEquals(expectedResult.get(row, column), actualResult.get(row, column), 0.30f,
                            c + " " + candidate.name() + " row=" + row + " column=" + column);
                }
            }
            if (candidate.name().equals("GPU")) {
                assertEquals(gpuCallsBefore + 1, GpuOps.gpuCalls(), "GPU provider counter " + c);
            }
        }
    }

    static void batchDotProductF32Q8MatchesNaiveLighter(BatchDotProductFuzzCases.Case c, Candidate candidate,
            GemmKernel kernel) {
        Lighter expected = naiveOnly();
        Lighter actual = candidate.lighter();
        TensorRef expectedA = expected.allocate(DType.F32, TensorShape.of(c.aRows(), c.aColumns()));
        TensorRef expectedResult = expected.allocate(DType.F32, TensorShape.of(c.resultRows(), c.resultColumns()));
        TensorRef actualA = actual.allocate(DType.F32, TensorShape.of(c.aRows(), c.aColumns()));
        TensorRef actualResult = actual.allocate(DType.F32, TensorShape.of(c.resultRows(), c.resultColumns()));
        Q8ByteBufferTensor expectedQ8 = q8Tensor(c.bRows(), c.bColumns(), c.seed() + 23);
        Q8ByteBufferTensor actualQ8 = q8Tensor(c.bRows(), c.bColumns(), c.seed() + 23);
        TensorRef expectedB = TensorRef.borrowed(expectedQ8);
        TensorRef actualB = TensorRef.borrowed(actualQ8);

        fill(expectedA, c.seed());
        fill(actualA, c.seed());

        expected.batchDotProduct(operation(c, expectedResult, expectedA, expectedB, GemmKernel.BATCH));
        actual.batchDotProduct(operation(c, actualResult, actualA, actualB, kernel));

        for (int row = 0; row < c.resultRows(); row++) {
            for (int column = 0; column < c.resultColumns(); column++) {
                assertEquals(expectedResult.underlying().get(row, column), actualResult.underlying().get(row, column),
                        0.03f, c + " row=" + row + " column=" + column);
            }
        }
    }

    static void panamaBatchDotProductSupportsProductionDTypesWithoutFallback(DTypeCase dtypeCase,
            BatchDotProductFuzzCases.Case c, GemmKernel kernel) {
        Lighter expected = naiveOnly();
        io.dropwizard.metrics5.MetricRegistry metrics = new io.dropwizard.metrics5.MetricRegistry();
        Lighter actual = new Lighter(metrics, Map.of(TensorProviderKind.PANAMA, new PanamaOps()));
        TensorRef expectedA = operand(expected, dtypeCase.aType(), c.aRows(), c.aColumns(), c.seed());
        TensorRef expectedB = operand(expected, dtypeCase.bType(), c.bRows(), c.bColumns(), c.seed() + 23);
        TensorRef expectedResult = expected.allocate(DType.F32, TensorShape.of(c.resultRows(), c.resultColumns()));
        TensorRef actualA = operand(actual, dtypeCase.aType(), c.aRows(), c.aColumns(), c.seed());
        TensorRef actualB = operand(actual, dtypeCase.bType(), c.bRows(), c.bColumns(), c.seed() + 23);
        TensorRef actualResult = actual.allocate(DType.F32, TensorShape.of(c.resultRows(), c.resultColumns()));

        expected.batchDotProduct(operation(c, expectedResult, expectedA, expectedB, GemmKernel.BATCH));
        actual.batchDotProduct(operation(c, actualResult, actualA, actualB, kernel));

        assertClose(dtypeCase, c, expectedResult, actualResult);
        boolean bf16OneRowFallback = kernel == GemmKernel.TILED && c.resultRows() == 1
                && dtypeCase.aType() == DType.BF16 && dtypeCase.bType() == DType.BF16;
        long expectedProviderCalls = kernel == GemmKernel.TILED && !bf16OneRowFallback
                ? (c.rowChunkSize() + 7 - 1) / 7
                : 1;
        assertEquals(expectedProviderCalls, metrics.meter(new io.dropwizard.metrics5.MetricName("tensor2.batch_dot_product",
                Map.of(Lighter.TENSOR_OP_KEY, TensorProviderKind.PANAMA.name()))).getCount(), dtypeCase + " " + c);
        assertEquals(0, metrics.meter(new io.dropwizard.metrics5.MetricName("tensor2.batch_dot_product",
                Map.of(Lighter.TENSOR_OP_KEY, TensorProviderKind.NAIVE.name()))).getCount(), dtypeCase + " " + c);
    }

    static void panamaBf16Bf16Bf16MatchesNaive(BatchDotProductFuzzCases.Case c, GemmKernel kernel) {
        Lighter expected = naiveOnly();
        Lighter actual = new Lighter(nullMetricRegistry(), Map.of(TensorProviderKind.PANAMA, new PanamaOps()));
        TensorRef expectedA = operand(expected, DType.BF16, c.aRows(), c.aColumns(), c.seed());
        TensorRef expectedB = operand(expected, DType.BF16, c.bRows(), c.bColumns(), c.seed() + 23);
        TensorRef expectedResult = expected.allocate(DType.BF16, TensorShape.of(c.resultRows(), c.resultColumns()));
        TensorRef actualA = operand(actual, DType.BF16, c.aRows(), c.aColumns(), c.seed());
        TensorRef actualB = operand(actual, DType.BF16, c.bRows(), c.bColumns(), c.seed() + 23);
        TensorRef actualResult = actual.allocate(DType.BF16, TensorShape.of(c.resultRows(), c.resultColumns()));

        expected.batchDotProduct(operation(c, expectedResult, expectedA, expectedB, GemmKernel.BATCH));
        actual.batchDotProduct(operation(c, actualResult, actualA, actualB, kernel));

        for (int row = 0; row < c.resultRows(); row++) {
            for (int column = 0; column < c.resultColumns(); column++) {
                assertEquals(expectedResult.get(row, column), actualResult.get(row, column), 0.001f,
                        c + " row=" + row + " column=" + column);
            }
        }
    }

    static void rowBf16Bf16Bf16MatchesNaive(BatchDotProductFuzzCases.Case c, Candidate candidate, GemmKernel kernel) {
        Lighter expected = naiveOnly();
        Lighter actual = candidate.lighter();
        TensorRef expectedA = operand(expected, DType.BF16, c.aRows(), c.aColumns(), c.seed());
        TensorRef expectedB = operand(expected, DType.BF16, c.bRows(), c.bColumns(), c.seed() + 23);
        TensorRef expectedResult = expected.allocate(DType.BF16, TensorShape.of(c.resultRows(), c.resultColumns()));
        TensorRef actualA = operand(actual, DType.BF16, c.aRows(), c.aColumns(), c.seed());
        TensorRef actualB = operand(actual, DType.BF16, c.bRows(), c.bColumns(), c.seed() + 23);
        TensorRef actualResult = actual.allocate(DType.BF16, TensorShape.of(c.resultRows(), c.resultColumns()));

        expected.batchDotProduct(operation(c, expectedResult, expectedA, expectedB, GemmKernel.BATCH));
        actual.batchDotProduct(operation(c, actualResult, actualA, actualB, kernel)
                .kernel(kernel).threading(Threading.PROVIDER));

        for (int row = 0; row < c.resultRows(); row++) {
            for (int column = 0; column < c.resultColumns(); column++) {
                assertEquals(expectedResult.get(row, column), actualResult.get(row, column), 0.001f,
                        c + " " + candidate.name() + " row=" + row + " column=" + column);
            }
        }
    }

    static Stream<Arguments> rowBf16Candidates() {
        Candidate panama = new Candidate("PANAMA", true, () -> new Lighter(nullMetricRegistry(),
                Map.of(TensorProviderKind.PANAMA, new PanamaOps())));
        Candidate simd = new Candidate("SIMD", NativeOps.isAvailable(), () -> new Lighter(nullMetricRegistry(),
                Map.of(TensorProviderKind.SIMD, new NativeOps(), TensorProviderKind.PANAMA, new PanamaOps())));
        return BatchDotProductFuzzCases.cases()
                .flatMap(args -> Stream.of(panama, simd).filter(Candidate::enabled).flatMap(candidate -> kernelsFor((BatchDotProductFuzzCases.Case) args.get()[0], DType.F32,
                        DType.F32, DType.F32).stream()
                        .map(kernel -> Arguments.of(args.get()[0], candidate, kernel))));
    }

    static Stream<Arguments> bf16OutputCases() {
        return BatchDotProductFuzzCases.cases().flatMap(args -> kernelsFor((BatchDotProductFuzzCases.Case) args.get()[0], DType.BF16, DType.BF16,
                DType.BF16).stream().map(kernel -> Arguments.of(args.get()[0], kernel)));
    }

    static Stream<Arguments> focusedBf16OutputCases() {
        Stream<BatchDotProductFuzzCases.Case> edgeCases = BatchDotProductFuzzCases.cases()
                .map(Arguments::get)
                .map(values -> (BatchDotProductFuzzCases.Case) values[0])
                .filter(c -> c.columnLength() >= 64)
                .limit(8);
        Stream<BatchDotProductFuzzCases.Case> modelCases = Stream.of(
                new BatchDotProductFuzzCases.Case("embedding_mlp_gate_up", 10, 0, 0, 0,
                        512, 0, 0, 2048, 701),
                new BatchDotProductFuzzCases.Case("embedding_mlp_down", 10, 0, 0, 0,
                        2048, 0, 0, 512, 703),
                new BatchDotProductFuzzCases.Case("embedding_attention", 10, 0, 0, 0,
                        512, 0, 0, 1024, 705),
                new BatchDotProductFuzzCases.Case("embedding_ple", 10, 0, 0, 0,
                        512, 0, 0, 12288, 707));
        return Stream.concat(edgeCases, modelCases)
                .flatMap(c -> Stream.of(GemmKernel.BATCH, GemmKernel.ROW, GemmKernel.TILED)
                        .map(kernel -> Arguments.of(c, kernel)));
    }

    static Stream<Arguments> focusedRowBf16Candidates() {
        Candidate panama = new Candidate("PANAMA", true, () -> new Lighter(nullMetricRegistry(),
                Map.of(TensorProviderKind.PANAMA, new PanamaOps())));
        Candidate simd = new Candidate("SIMD", NativeOps.isAvailable(), () -> new Lighter(nullMetricRegistry(),
                Map.of(TensorProviderKind.SIMD, new NativeOps(), TensorProviderKind.PANAMA, new PanamaOps())));
        Stream<BatchDotProductFuzzCases.Case> edgeCases = BatchDotProductFuzzCases.cases()
                .map(Arguments::get)
                .map(values -> (BatchDotProductFuzzCases.Case) values[0])
                .filter(c -> c.columnLength() >= 64)
                .limit(8);
        Stream<BatchDotProductFuzzCases.Case> modelCases = Stream.of(
                new BatchDotProductFuzzCases.Case("embedding_mlp_gate_up", 10, 0, 0, 0,
                        512, 0, 0, 2048, 701),
                new BatchDotProductFuzzCases.Case("embedding_mlp_down", 10, 0, 0, 0,
                        2048, 0, 0, 512, 703),
                new BatchDotProductFuzzCases.Case("embedding_attention", 10, 0, 0, 0,
                        512, 0, 0, 1024, 705),
                new BatchDotProductFuzzCases.Case("embedding_ple", 10, 0, 0, 0,
                        512, 0, 0, 12288, 707));
        return Stream.concat(edgeCases, modelCases)
                .flatMap(c -> Stream.of(panama, simd).filter(Candidate::enabled)
                        .flatMap(candidate -> Stream.of(GemmKernel.BATCH, GemmKernel.ROW, GemmKernel.TILED)
                                .map(kernel -> Arguments.of(c, candidate, kernel))));
    }

    static Stream<Arguments> casesAndCandidates() {
        Candidate panama = new Candidate("PANAMA", true, () -> new Lighter(nullMetricRegistry(), Map.of(
                TensorProviderKind.PANAMA, new PanamaOps(),
                TensorProviderKind.NAIVE, new NaiveOps())));
        Candidate simd = new Candidate("SIMD", NativeOps.isAvailable(), () -> new Lighter(nullMetricRegistry(), Map.of(
                TensorProviderKind.SIMD, new NativeOps(),
                TensorProviderKind.PANAMA, new PanamaOps(),
                TensorProviderKind.NAIVE, new NaiveOps())));
        return BatchDotProductFuzzCases.cases()
                .flatMap(args -> Stream.of(panama, simd).filter(Candidate::enabled).flatMap(candidate -> kernelsFor((BatchDotProductFuzzCases.Case) args.get()[0], DType.F32,
                        DType.F32, DType.F32).stream()
                        .map(kernel -> Arguments.of(args.get()[0], candidate, kernel))));
    }

    static Stream<Arguments> q8CasesAndCandidates() {
        Candidate panama = new Candidate("PANAMA", true, () -> new Lighter(nullMetricRegistry(), Map.of(
                TensorProviderKind.PANAMA, new PanamaOps(),
                TensorProviderKind.NAIVE, new NaiveOps())));
        Candidate simd = new Candidate("SIMD", NativeOps.isAvailable(), () -> new Lighter(nullMetricRegistry(), Map.of(
                TensorProviderKind.SIMD, new NativeOps(),
                TensorProviderKind.PANAMA, new PanamaOps(),
                TensorProviderKind.NAIVE, new NaiveOps())));
        return BatchDotProductFuzzCases.q8Cases()
                .flatMap(args -> Stream.of(panama, simd).filter(Candidate::enabled).flatMap(candidate -> kernelsFor((BatchDotProductFuzzCases.Case) args.get()[0], DType.F32,
                        DType.I8, DType.F32).stream()
                        .map(kernel -> Arguments.of(args.get()[0], candidate, kernel))));
    }

    static Stream<Arguments> sharedI8Q4CasesAndCandidates() {
        Candidate panama = new Candidate("PANAMA", true, () -> new Lighter(nullMetricRegistry(), Map.of(
                TensorProviderKind.PANAMA, new PanamaOps(), TensorProviderKind.NAIVE, new NaiveOps())));
        Candidate simd = new Candidate("SIMD", NativeOps.isAvailable(), () -> new Lighter(nullMetricRegistry(), Map.of(
                TensorProviderKind.SIMD, new NativeOps(), TensorProviderKind.PANAMA, new PanamaOps(),
                TensorProviderKind.NAIVE, new NaiveOps())));
        return BatchDotProductFuzzCases.sharedI8Q4Cases()
                .flatMap(args -> Stream.of(panama, simd).filter(Candidate::enabled).flatMap(candidate -> kernelsFor((BatchDotProductFuzzCases.Case) args.get()[0], DType.I8,
                        DType.Q4, DType.F32).stream()
                        .map(kernel -> Arguments.of(args.get()[0], candidate, kernel))));
    }

    static void gpuSharedI8Q4CasesMatchCpuOracle(BatchDotProductFuzzCases.Case c, GemmKernel kernel) {
        try (GpuBatchDotHarness gpu = GpuBatchDotHarness.create()) {
            Lighter expected = naiveOnly();
            try (TensorRef expectedA = sharedOperand(expected, DType.I8, c.aRows(), c.aColumns(), c.seed(), false);
                 TensorRef expectedB = sharedOperand(expected, DType.Q4, c.bRows(), c.bColumns(), c.seed() + 17, true);
                 TensorRef expectedResult = expected.allocate(DType.F32,
                         TensorShape.of(c.resultRows(), c.resultColumns()));
                 TensorRef gpuA = gpu.toGpu(expectedA);
                 TensorRef gpuB = gpu.toGpu(expectedB);
                 TensorRef gpuResult = gpu.lighter().allocate(DType.F32,
                         TensorShape.of(c.resultRows(), c.resultColumns()), "gpu")) {
                expected.batchDotProduct(operation(c, expectedResult, expectedA, expectedB, GemmKernel.BATCH));
                try {
                    gpu.lighter().batchDotProduct(operation(c, gpuResult, gpuA, gpuB, kernel));
                } catch (IllegalStateException | UnsupportedOperationException unsupported) {
                    Assumptions.assumeTrue(false, "GPU case unsupported: " + unsupported.getMessage());
                }
                try (TensorRef actualResult = gpu.lighter().to(gpuResult, "cpu")) {
                    assertClose(new DTypeCase(DType.I8, DType.Q4, 0.30f), c, expectedResult, actualResult);
                }
            }
        } catch (IllegalArgumentException | IllegalStateException unsupported) {
            Assumptions.assumeTrue(false, "GPU case unsupported: " + unsupported.getMessage());
        }
    }

    static void gpuSingleSharedI8Q4CaseMatchesCpuOracle() {
        Arguments arguments = gpuSharedI8Q4Cases().findFirst().orElseThrow();
        Object[] values = arguments.get();
        gpuSharedI8Q4CasesMatchCpuOracle((BatchDotProductFuzzCases.Case) values[0], (GemmKernel) values[1]);
    }

    static void gpuQ4LeadingTransposeViewMatchesCpuOracle() {
        Lighter storage = new Lighter(nullMetricRegistry());
        try (TensorRef denseWeights = storage.allocate(DType.F32, TensorShape.of(6, 64));
             TensorRef input = storage.allocate(DType.F32, TensorShape.of(1, 64))) {
            fill(denseWeights, 3701);
            fill(input, 3702);
            try (TensorRef q4Weights = storage.reshape(denseWeights, DType.Q4);
                  TensorRef q4HeadLayout = storage.view(new ReshapeView().source(q4Weights)
                          .shape(TensorShape.of(2, 3, 64)));
                  TensorRef q4Transposed = storage.view(new TransposeView().source(q4HeadLayout)
                          .dimensions(0, 1));
                  TensorRef q4Rows = q4Transposed.slice(1)) {
                Lighter oracle = naiveOnly();
                try (TensorRef cpuExpected = oracle.allocate(DType.F32, TensorShape.of(1, 2))) {
                    oracle.batchDotProduct(new BatchDotProduct()
                            .result(cpuExpected).a(input).b(q4Rows)
                            .columnLength(64).bRowOffset(0).rowChunkSize(2));

                    try (TensorRef denseRowsF32 = storage.allocate(DType.F32, TensorShape.of(2, 64))) {
                        for (int row = 0; row < 2; row++) {
                            for (int column = 0; column < 64; column++) {
                                denseRowsF32.set(q4Rows.get(row, column), row, column);
                            }
                        }
                        try (TensorRef denseRowsQ4 = storage.reshape(denseRowsF32, DType.Q4);
                             TensorRef cpuDenseExpected = oracle.allocate(DType.F32, TensorShape.of(1, 2))) {
                            oracle.batchDotProduct(new BatchDotProduct()
                                    .result(cpuDenseExpected).a(input).b(denseRowsQ4)
                                    .columnLength(64).bRowOffset(0).rowChunkSize(2));

                            try (GpuBatchDotHarness gpu = GpuBatchDotHarness.create();
                                 TensorRef gpuInput = gpu.toGpu(input);
                                 TensorRef gpuQ4Weights = gpu.toGpu(q4Weights);
                                 TensorRef gpuHeadLayout = gpu.lighter().view(new ReshapeView().source(gpuQ4Weights)
                                         .shape(TensorShape.of(2, 3, 64)));
                                 TensorRef gpuTransposed = gpu.lighter().view(new TransposeView()
                                         .source(gpuHeadLayout).dimensions(0, 1));
                                 TensorRef gpuRows = gpuTransposed.slice(1);
                                 TensorRef gpuResult = gpu.lighter().allocate(DType.F32, TensorShape.of(1, 2), "gpu");
                                 TensorRef gpuDenseWeights = gpu.toGpu(denseRowsQ4);
                                 TensorRef gpuDenseResult = gpu.lighter().allocate(DType.F32,
                                         TensorShape.of(1, 2), "gpu")) {
                                 System.out.println("[gpu-q4-view-diagnostic] cpu-transposed " + q4ViewLayout(q4Rows));
                                 System.out.println("[gpu-q4-view-diagnostic] gpu-transposed " + q4ViewLayout(gpuRows));
                                 System.out.println("[gpu-q4-view-diagnostic] gpu-dense " + q4ViewLayout(gpuDenseWeights));
                                 printQ4Rows("cpu-transposed", q4Rows);
                                 printQ4Rows("gpu-transposed", gpuRows);
                                 printQ4Rows("gpu-dense", gpuDenseWeights);

                                long callsBefore = GpuOps.gpuCalls();
                                gpu.lighter().batchDotProduct(new BatchDotProduct()
                                        .result(gpuResult).a(gpuInput).b(gpuRows)
                                        .columnLength(64).bRowOffset(0).rowChunkSize(2));
                                assertEquals(callsBefore + 1, GpuOps.gpuCalls(),
                                        "transposed Q4 view must run on GPU");

                                long denseCallsBefore = GpuOps.gpuCalls();
                                gpu.lighter().batchDotProduct(new BatchDotProduct()
                                        .result(gpuDenseResult).a(gpuInput).b(gpuDenseWeights)
                                        .columnLength(64).bRowOffset(0).rowChunkSize(2));
                                assertEquals(denseCallsBefore + 1, GpuOps.gpuCalls(),
                                        "dense Q4 control must run on GPU");

                                try (TensorRef actual = gpu.lighter().to(gpuResult, "cpu");
                                     TensorRef denseActual = gpu.lighter().to(gpuDenseResult, "cpu")) {
                                    boolean transposedMatches = true;
                                    boolean denseMatches = true;
                                    for (int row = 0; row < 2; row++) {
                                        float transposedError = Math.abs(cpuExpected.get(0, row) - actual.get(0, row));
                                        float denseError = Math.abs(cpuDenseExpected.get(0, row) - denseActual.get(0, row));
                                        System.out.printf("[gpu-q4-view-diagnostic] row=%d cpuView=%f gpuView=%f "
                                                        + "viewError=%f cpuDense=%f gpuDense=%f denseError=%f%n",
                                                row, cpuExpected.get(0, row), actual.get(0, row), transposedError,
                                                cpuDenseExpected.get(0, row), denseActual.get(0, row), denseError);
                                        transposedMatches &= transposedError <= 0.30f;
                                        denseMatches &= denseError <= 0.30f;
                                    }
                                    assertTrue(denseMatches, "contiguous Q4 GPU control differs from CPU oracle");
                                    assertTrue(transposedMatches, "transposed Q4 GPU view differs from CPU oracle");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private static String q4ViewLayout(TensorRef tensor) {
        TensorRef scale = Q4Layout.scale(tensor);
        int[] secondRow = new int[tensor.dims()];
        if (tensor.shape().first() > 1) secondRow[0] = 1;
        String scaleDescription = scale == null ? "none"
                : "shape=" + Arrays.toString(scale.shape().shapeArray())
                        + ",strides=" + Arrays.toString(scale.strides())
                        + ",offset0=" + scale.storageElementOffset(new int[scale.dims()])
                        + ",offset1=" + scale.storageElementOffset(new int[] { 1, 0 });
        return "device=" + tensor.device() + ",shape=" + Arrays.toString(tensor.shape().shapeArray())
                + ",strides=" + Arrays.toString(tensor.strides())
                + ",storageOffset0=" + tensor.storageElementOffset(new int[tensor.dims()])
                + ",storageOffset1=" + tensor.storageElementOffset(secondRow)
                + ",scale{" + scaleDescription + "}";
    }

    private static void printQ4Rows(String name, TensorRef tensor) {
        TensorRef scale = Q4Layout.scale(tensor);
        System.out.printf("[gpu-q4-view-diagnostic] %s handles payload=%d scale=%d%n",
                name, tensor.deviceHandle(), scale == null ? 0L : scale.deviceHandle());
        for (int row = 0; row < tensor.shape().first(); row++) {
            int payloadOffset = tensor.storageElementOffset(row, 0) / 2;
            int scaleOffset = scale == null ? -1 : scale.storageElementOffset(row, 0) * DType.F32.size();
            int scaleRowStride = scale == null ? -1 : scale.stride(0) * DType.F32.size();
            String values = "gpu".equals(tensor.device()) ? "device-gpu"
                    : String.format("q4=[%f,%f,%f,%f] scales=%s", tensor.get(row, 0), tensor.get(row, 16),
                            tensor.get(row, 32), tensor.get(row, 48), scale == null ? "none" : scaleValues(scale, row));
            System.out.printf("[gpu-q4-view-diagnostic] %s row=%d payloadByteOffset=%d "
                            + "payloadRowStrideBytes=%d scaleByteOffset=%d scaleRowStrideBytes=%d %s%n",
                    name, row, payloadOffset, tensor.stride() / 2, scaleOffset, scaleRowStride, values);
        }
    }

    private static String scaleValues(TensorRef scale, int row) {
        StringBuilder values = new StringBuilder("[");
        for (int column = 0; column < scale.shape().last(); column++) {
            if (column > 0) values.append(',');
            values.append(scale.get(row, column));
        }
        return values.append(']').toString();
    }

    static Stream<Arguments> gpuSharedI8Q4Cases() {
        return BatchDotProductFuzzCases.sharedI8Q4Cases()
                .flatMap(args -> kernelsFor((BatchDotProductFuzzCases.Case) args.get()[0], DType.I8, DType.Q4,
                        DType.F32).stream().map(kernel -> Arguments.of(args.get()[0], kernel)));
    }

    static Stream<Arguments> panamaStrictDTypeCases() {
        List<DTypeCase> denseCases = List.of(
                new DTypeCase(DType.F32, DType.BF16, 0.03f),
                new DTypeCase(DType.BF16, DType.BF16, 0.06f));
        List<DTypeCase> q4Cases = List.of(
                new DTypeCase(DType.F32, DType.Q4, 0.08f),
                new DTypeCase(DType.I8, DType.Q4, 0.08f),
                new DTypeCase(DType.BF16, DType.Q4, 0.10f));
        return Stream.concat(
                BatchDotProductFuzzCases.cases().flatMap(args -> denseCases.stream()
                        .flatMap(dtypeCase -> kernelsFor((BatchDotProductFuzzCases.Case) args.get()[0], dtypeCase.aType(), dtypeCase.bType(), DType.F32).stream()
                                .map(kernel -> Arguments.of(dtypeCase, args.get()[0], kernel)))),
                BatchDotProductFuzzCases.q8Cases().flatMap(args -> q4Cases.stream()
                        .flatMap(dtypeCase -> kernelsFor((BatchDotProductFuzzCases.Case) args.get()[0], dtypeCase.aType(), dtypeCase.bType(), DType.F32).stream()
                                .map(kernel -> Arguments.of(dtypeCase, args.get()[0], kernel)))));
    }

    private static List<GemmKernel> kernelsFor(BatchDotProductFuzzCases.Case c, DType a, DType b, DType result) {
        List<GemmKernel> kernels = new java.util.ArrayList<>(List.of(
                GemmKernel.BATCH, GemmKernel.ROW, GemmKernel.TILED));
        boolean dense = (a == DType.F32 && (b == DType.F32 || b == DType.BF16 || b == DType.I8))
                || (a == DType.BF16 && (b == DType.BF16 || b == DType.Q4));
        boolean aligned = b != DType.I8 && b != DType.Q4
                || aligned(c.aColumnOffset(), c.bColumnOffset(), c.columnLength());
        if ((result == DType.F32 || (result == DType.BF16 && a == DType.BF16 && b == DType.BF16))
                && dense && aligned) {
            kernels.add(GemmKernel.CHUNK);
        }
        return kernels;
    }

    private static boolean aligned(int inputOffset, int weightOffset, int length) {
        return inputOffset % 32 == 0 && weightOffset % 32 == 0 && length % 32 == 0;
    }

    private static BatchDotProduct operation(BatchDotProductFuzzCases.Case c, TensorRef result, TensorRef a,
            TensorRef b, GemmKernel kernel) {
        BatchDotProduct operation = new BatchDotProduct()
                .result(result)
                .a(a)
                .b(b)
                .aRowOffset(c.aRowOffset())
                .aColumnOffset(c.aColumnOffset())
                .bColumnOffset(c.bColumnOffset())
                .columnLength(c.columnLength())
                .resultRowOffset(c.resultRowOffset())
                .bRowOffset(c.bRowOffset())
                .rowChunkSize(c.rowChunkSize())
                .kernel(kernel);
        return kernel == GemmKernel.TILED
                ? operation.threading(Threading.PROVIDER).tileSize(7)
                : operation;
    }

    private static Lighter naiveOnly() {
        return new Lighter(nullMetricRegistry(), Map.of(TensorProviderKind.NAIVE, new NaiveOps()));
    }

    private static TensorRef operand(Lighter lighter, DType dType, int rows, int columns, int seed) {
        if (dType == DType.Q4) {
            return TensorRef.owned(q4Tensor(rows, columns, seed));
        }
        TensorRef dense = lighter.allocate(DType.F32, TensorShape.of(rows, columns));
        fill(dense, seed);
        if (dType == DType.F32) {
            return dense;
        }
        TensorRef converted = lighter.reshape(dense, dType);
        dense.close();
        return converted;
    }

    private static TensorRef sharedOperand(Lighter lighter, DType dType, int rows, int columns, int seed,
            boolean weight) {
        if (dType == DType.Q4) {
            FloatBufferTensor dense = new FloatBufferTensor(TensorShape.of(rows, columns));
            for (int row = 0; row < rows; row++) {
                for (int column = 0; column < columns; column++) {
                    dense.set(BatchDotProductFuzzCases.weightValue(row, column, seed), row, column);
                }
            }
            return TensorRef.owned(new Q4ByteBufferTensor(dense));
        }
        TensorRef dense = lighter.allocate(DType.F32, TensorShape.of(rows, columns));
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < columns; column++) {
                dense.set(BatchDotProductFuzzCases.inputValue(row, column, seed), row, column);
            }
        }
        TensorRef converted = lighter.reshape(dense, dType);
        dense.close();
        return converted;
    }

    private static io.dropwizard.metrics5.MetricRegistry nullMetricRegistry() {
        return new io.dropwizard.metrics5.MetricRegistry();
    }

    private static void fill(TensorRef tensor, int seed) {
        for (int row = 0; row < tensor.shape().first(); row++) {
            for (int column = 0; column < tensor.shape().last(); column++) {
                float value = ((row * 17 + column * 31 + seed) % 257 - 128) / 64.0f;
                tensor.underlying().set(value, row, column);
            }
        }
    }

    private static final class GpuBatchDotHarness implements AutoCloseable {
        private final GpuBufferAllocator allocator;
        private final GpuOps ops;
        private final Lighter lighter;

        private GpuBatchDotHarness(GpuBufferAllocator allocator, GpuOps ops) {
            this.allocator = allocator;
            this.ops = ops;
            this.lighter = new Lighter(nullMetricRegistry(), Map.of(TensorProviderKind.GPU, ops));
            this.lighter.registerDeviceAllocator(allocator);
        }

        static GpuBatchDotHarness create() {
            GpuBufferAllocator allocator = null;
            try {
                allocator = new GpuBufferAllocator();
                GpuOps ops = new GpuOps();
                return new GpuBatchDotHarness(allocator, ops);
            } catch (Throwable failure) {
                if (allocator != null) {
                    allocator.close();
                }
                Assumptions.assumeTrue(false, "GPU unavailable: " + failure);
                throw new AssertionError(failure);
            }
        }

        Lighter lighter() {
            return lighter;
        }

        TensorRef toGpu(TensorRef source) {
            return lighter.to(source, "gpu");
        }

        @Override
        public void close() {
            try {
                ops.close();
            } finally {
                allocator.close();
            }
        }
    }

    private static Q8ByteBufferTensor q8Tensor(int rows, int columns, int seed) {
        FloatBufferTensor dense = new FloatBufferTensor(TensorShape.of(rows, columns));
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < columns; column++) {
                float value = ((row * 13 + column * 19 + seed) % 251 - 125) / 96.0f;
                dense.set(value, row, column);
            }
        }
        return new Q8ByteBufferTensor(dense);
    }

    private static Q4ByteBufferTensor q4Tensor(int rows, int columns, int seed) {
        FloatBufferTensor dense = new FloatBufferTensor(TensorShape.of(rows, columns));
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < columns; column++) {
                float value = ((row * 13 + column * 19 + seed) % 251 - 125) / 96.0f;
                dense.set(value, row, column);
            }
        }
        return new Q4ByteBufferTensor(dense);
    }

    private static void assertClose(DTypeCase dtypeCase, BatchDotProductFuzzCases.Case c, TensorRef expected,
            TensorRef actual) {
        for (int row = 0; row < c.resultRows(); row++) {
            for (int column = 0; column < c.resultColumns(); column++) {
                assertEquals(expected.underlying().get(row, column), actual.underlying().get(row, column),
                        dtypeCase.tolerance(), dtypeCase + " " + c + " row=" + row + " column=" + column);
            }
        }
    }

    record DTypeCase(DType aType, DType bType, float tolerance) {
        @Override
        public String toString() {
            return aType + "x" + bType;
        }
    }

    record Candidate(String name, boolean enabled, Supplier<Lighter> lighterFactory) {
        Lighter lighter() {
            return lighterFactory.get();
        }

        @Override
        public String toString() {
            return name;
        }
    }
}
