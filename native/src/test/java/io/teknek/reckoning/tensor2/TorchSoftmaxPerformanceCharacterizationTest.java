package io.teknek.reckoning.tensor2;

import io.dropwizard.metrics5.MetricRegistry;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertTrue;

class TorchSoftmaxPerformanceCharacterizationTest {
    private static volatile float sink;

    @Test
    void reportsFusedAgainstSourceOrderedSoftmaxForPanamaAndNativeSimd() {
        Lighter panama = new Lighter(new MetricRegistry(), Map.of(
                TensorProviderKind.PANAMA, new PanamaOps()));
        characterizeProvider("PANAMA", panama, new DType[] { DType.F32, DType.BF16 },
                new ShapeCase[] { new ShapeCase(1, 512), new ShapeCase(1, 4096), new ShapeCase(32, 2048) });

        Assumptions.assumeTrue(NativeOps.isAvailable(), "Native SIMD provider is unavailable");
        try (NativeOps nativeOps = new NativeOps()) {
            Lighter nativeLighter = new Lighter(new MetricRegistry(), Map.of(TensorProviderKind.SIMD, nativeOps));
            characterizeProvider("SIMD", nativeLighter, new DType[] { DType.F32 },
                    new ShapeCase[] { new ShapeCase(1, 512), new ShapeCase(1, 4096), new ShapeCase(32, 2048) });
        }
    }

    private static void characterizeProvider(String provider, Lighter lighter, DType[] dtypes,
            ShapeCase[] shapes) {
        CompositeOps composites = new CompositeOps(lighter);
        for (DType dtype : dtypes) {
            for (ShapeCase shape : shapes) {
                try (TensorRef source = lighter.allocate(dtype, TensorShape.of(shape.rows(), shape.columns()));
                     TensorRef fusedInput = lighter.allocate(dtype, TensorShape.of(shape.rows(), shape.columns()))) {
                    fill(source);
                    long[] fusedTimes = new long[5];
                    long[] splitTimes = new long[5];
                    for (int sample = -2; sample < fusedTimes.length; sample++) {
                        fusedInput.memorySegment().copyFrom(source.memorySegment());
                        long fusedStart = System.nanoTime();
                        for (int row = 0; row < shape.rows(); row++) {
                            try (TensorRef rowView = fusedInput.slice(row)) {
                                composites.scaledSoftMax(new ScaledSoftMax(1.0f).target(rowView)
                                        .offsetAndLength(0, shape.columns()));
                            }
                        }
                        long fusedElapsed = System.nanoTime() - fusedStart;
                        long splitElapsed = sourceOrderedSoftmax(lighter, source, dtype);
                        if (sample >= 0) {
                            fusedTimes[sample] = fusedElapsed;
                            splitTimes[sample] = splitElapsed;
                        }
                    }
                    Arrays.sort(fusedTimes);
                    Arrays.sort(splitTimes);
                    double fusedMicros = fusedTimes[fusedTimes.length / 2] / 1_000.0;
                    double splitMicros = splitTimes[splitTimes.length / 2] / 1_000.0;
                    System.out.printf("softmax path=%s dtype=%s shape=[%d,%d] fused_us=%.2f separate_us=%.2f split/fused=%.3f%n",
                            provider, dtype, shape.rows(), shape.columns(), fusedMicros, splitMicros,
                            splitMicros / fusedMicros);
                    assertTrue(fusedMicros > 0.0 && splitMicros > 0.0);
                }
            }
        }
    }

    private static long sourceOrderedSoftmax(Lighter lighter, TensorRef source, DType queryDType) {
        long start = System.nanoTime();
        try (MaxReductionResult max = lighter.max(new MaxReduction(source).dim(-1).keepDim(true));
             TensorRef shifted = lighter.subtract(source, max.values());
             TensorRef probabilitiesF32 = lighter.softmax(new Softmax(shifted).dim(-1).dtype(DType.F32))) {
            if (queryDType == DType.F32) {
                sink = probabilitiesF32.get(0, 0);
            } else {
                try (TensorRef probabilities = lighter.reshape(probabilitiesF32, queryDType)) {
                    sink = probabilities.get(0, 0);
                }
            }
            return System.nanoTime() - start;
        }
    }

    private static void fill(TensorRef target) {
        for (int row = 0; row < target.shape().first(); row++) {
            for (int column = 0; column < target.shape().last(); column++) {
                target.set(((row * 37 + column * 17) % 251 - 125) * 0.19f, row, column);
            }
        }
    }

    private record ShapeCase(int rows, int columns) {
    }
}
