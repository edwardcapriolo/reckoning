package io.teknek.reckoning.tensor2;

import io.dropwizard.metrics5.MetricRegistry;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.Random;
import java.util.concurrent.ForkJoinPool;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class MaxReductionTest {
    @Test
    void panamaMatchesNaiveAcrossDtypesRanksOffsetsAndVectorTails() {
        Random random = new Random(0x535041524b4d4158L);
        for (DType dtype : new DType[] { DType.F32, DType.BF16, DType.F16 }) {
            for (int iteration = 0; iteration < 100; iteration++) {
                int rows = 1 + random.nextInt(11);
                int columns = 1 + random.nextInt(97);
                int[] dimensions = iteration % 2 == 0
                        ? new int[] { rows, columns }
                        : new int[] { 2, 3, rows, columns };
                assertRandomCase(dtype, dimensions, random);
            }
        }
    }

    @Test
    void preservesFirstZeroSignAndPropagatesNanLikeTorchMaxValues() {
        int rows = 5;
        int columns = 65;
        Lighter lighter = new Lighter();
        try (TensorRef input = lighter.allocate(DType.F32, TensorShape.of(rows, columns))) {
            for (int column = 0; column < columns; column++) {
                input.set(-10.0f, 0, column);
                input.set(column == 0 ? -0.0f : 0.0f, 1, column);
                input.set(-5.0f, 2, column);
                input.set(Float.NEGATIVE_INFINITY, 3, column);
                input.set(-10.0f, 4, column);
            }
            input.set(Float.NaN, 2, 31);
            input.set(6.0f, 2, 64);
            input.set(7.0f, 4, 9);
            input.set(7.0f, 4, 41);

            try (MaxReductionResult result = lighter.max(new MaxReduction(input).dim(-1).keepDim(true))) {
                assertEquals(-0.0f, result.values().get(1, 0));
                assertTrue(Float.floatToRawIntBits(result.values().get(1, 0)) < 0,
                        "The first tied zero must retain its negative sign");
                assertTrue(Float.isNaN(result.values().get(2, 0)), "PyTorch max propagates NaN in a reduced row");
                assertEquals(Float.NEGATIVE_INFINITY, result.values().get(3, 0));
                assertEquals(-10.0f, result.values().get(0, 0));
                assertEquals(0.0f, result.indices().get(0, 0));
                assertEquals(0.0f, result.indices().get(1, 0));
                assertEquals(31.0f, result.indices().get(2, 0));
                assertEquals(0.0f, result.indices().get(3, 0));
                assertEquals(7.0f, result.values().get(4, 0));
                assertEquals(9.0f, result.indices().get(4, 0));
                assertEquals(DType.F32, result.indices().dType());
            }
        }
    }

    @Test
    void panamaSchedulesIndependentRowsAndLighterDispatchesTheOperation() {
        int rows = 256;
        int columns = 257;
        ForkJoinPool pool = new ForkJoinPool(4);
        try {
            Lighter lighter = new Lighter(new MetricRegistry(), pool,
                    java.util.Map.of(TensorProviderKind.PANAMA, new PanamaOps(pool)));
            try (TensorRef input = lighter.allocate(DType.F32, TensorShape.of(rows, columns))) {
                for (int row = 0; row < rows; row++) {
                    for (int column = 0; column < columns; column++) {
                        input.set(-column, row, column);
                    }
                    input.set(row + 1.0f, row, row % columns);
                }

                try (MaxReductionResult result = lighter.max(new MaxReduction(input).dim(-1).keepDim(true))) {
                    for (int row = 0; row < rows; row++) {
                        assertEquals(row + 1.0f, result.values().get(row, 0));
                        assertEquals((float) (row % columns), result.indices().get(row, 0));
                    }
                }
            }
        } finally {
            pool.shutdown();
        }
    }

    @Test
    void rejectsReductionOfAnEmptyLastDimension() {
        Lighter lighter = new Lighter();
        try (TensorRef input = lighter.allocate(DType.F32, TensorShape.of(2, 0))) {
            assertThrows(IllegalArgumentException.class,
                    () -> lighter.max(new MaxReduction(input).dim(-1).keepDim(true)));
        }
    }

    @Test
    void squeezesReducedDimensionWhenKeepDimIsFalse() {
        Lighter lighter = new Lighter();
        try (TensorRef input = lighter.allocate(DType.F32, TensorShape.of(2, 2, 3, 5));
             MaxReductionResult result = initializeAndReduce(lighter, input, false)) {
            assertEquals(TensorShape.of(2, 2, 3), result.values().shape());
            assertEquals(TensorShape.of(2, 2, 3), result.indices().shape());
            assertEquals(4.0f, result.values().get(1, 1, 2));
            assertEquals(4.0f, result.indices().get(1, 1, 2));
        }
    }

    private static MaxReductionResult initializeAndReduce(Lighter lighter, TensorRef input, boolean keepDim) {
        int columns = input.shape().last();
        for (int offset = 0; offset < input.size(); offset++) {
            int[] coordinates = TensorLayouts.coordinates(input.shape(), offset);
            input.set(coordinates[coordinates.length - 1], coordinates);
        }
        return lighter.max(new MaxReduction(input).dim(-1).keepDim(keepDim));
    }

    private static void assertRandomCase(DType dtype, int[] dimensions, Random random) {
        int[] outputDimensions = Arrays.copyOf(dimensions, dimensions.length);
        outputDimensions[outputDimensions.length - 1] = 1;
        Lighter lighter = new Lighter();
        try (TensorRef naiveInput = lighter.allocate(dtype, TensorShape.of(dimensions));
             TensorRef panamaInput = lighter.allocate(dtype, TensorShape.of(dimensions));
             TensorRef naiveOutput = lighter.allocate(dtype, TensorShape.of(outputDimensions));
             TensorRef panamaOutput = lighter.allocate(dtype, TensorShape.of(outputDimensions));
             TensorRef naiveIndices = lighter.allocate(DType.F32, TensorShape.of(outputDimensions));
             TensorRef panamaIndices = lighter.allocate(DType.F32, TensorShape.of(outputDimensions))) {
            for (int offset = 0; offset < naiveInput.size(); offset++) {
                int[] coordinates = TensorLayouts.coordinates(naiveInput.shape(), offset);
                float value = random.nextFloat() * 40.0f - 20.0f;
                naiveInput.set(value, coordinates);
                panamaInput.set(value, coordinates);
            }

            MaxReduction naiveOperation = new MaxReduction(naiveInput).dim(-1).keepDim(true);
            naiveOperation.outputs(naiveOutput, naiveIndices);
            MaxReduction panamaOperation = new MaxReduction(panamaInput).dim(-1).keepDim(true);
            panamaOperation.outputs(panamaOutput, panamaIndices);
            assertTrue(new NaiveOps().maxReduction(naiveOperation).isRight());
            assertTrue(new PanamaOps().maxReduction(panamaOperation).isRight());

            assertEquals(naiveOutput.shape(), panamaOutput.shape());
            assertEquals(naiveIndices.shape(), panamaIndices.shape());
            assertEquals(dtype, panamaOutput.dType());
            assertEquals(DType.F32, panamaIndices.dType());
            for (int offset = 0; offset < naiveOutput.size(); offset++) {
                int[] coordinates = TensorLayouts.coordinates(naiveOutput.shape(), offset);
                assertEquals(Float.floatToIntBits(naiveOutput.get(coordinates)),
                        Float.floatToIntBits(panamaOutput.get(coordinates)),
                        "dtype=" + dtype + " shape=" + Arrays.toString(dimensions)
                                + " outputOffset=" + offset);
                assertEquals(naiveIndices.get(coordinates), panamaIndices.get(coordinates),
                        "index dtype=" + dtype + " shape=" + Arrays.toString(dimensions)
                                + " outputOffset=" + offset);
            }
        }
    }
}
