package io.teknek.reckoning.tensor2;

import io.dropwizard.metrics5.MetricRegistry;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.math.ActivationFunction;
import io.teknek.reckoning.math.WrappedForkJoinPool;
import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.model.tensorparallel.TensorParallelCollectives;
import io.teknek.reckoning.model.tensorparallel.TensorParallelContext;
import io.teknek.reckoning.safetensors.Config;
import io.teknek.reckoning.safetensors.WeightLoader;
import io.teknek.reckoning.tensor.KvBufferCacheSettings;
import org.junit.jupiter.api.Test;

import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.ForkJoinPool;

import static org.junit.jupiter.api.Assertions.assertTimeoutPreemptively;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

/** Reproduces nested provider scheduling through the real AbstractModel.runChunks path. */
class NestedProviderSchedulingDeadlockTest {
    @Test
    void runChunksAndProviderThreadingMustNotShareAStallingPool() {
        ForkJoinPool underlying = new ForkJoinPool(2, ForkJoinPool.defaultForkJoinWorkerThreadFactory,
                null, true);
        WrappedForkJoinPool modelPool = new WrappedForkJoinPool(underlying);
        MetricRegistry metrics = new MetricRegistry();
        Lighter lighter = new Lighter(metrics, underlying,
                Map.of(TensorProviderKind.PANAMA, new PanamaOps(underlying)));
        TestModel model = new TestModel(modelPool, lighter, metrics);
        try (TensorRef input = lighter.allocate(DType.F32, io.teknek.reckoning.tensor.TensorShape.of(2, 64));
             TensorRef weights = lighter.allocate(DType.Q4, io.teknek.reckoning.tensor.TensorShape.of(128, 64));
             TensorRef output = lighter.allocate(DType.F32, io.teknek.reckoning.tensor.TensorShape.of(2, 128))) {
            assertTimeoutPreemptively(Duration.ofMillis(500), () -> {
                var first = underlying.submit(() -> model.project(lighter, input, weights, output));
                var second = underlying.submit(() -> model.project(lighter, input, weights, output));
                first.join();
                second.join();
            });
        } finally {
            modelPool.close();
        }
    }

    private static final class TestModel extends AbstractModel {
        private TestModel(WrappedForkJoinPool pool, Lighter lighter, MetricRegistry metrics) {
            super(InferenceType.FULL_GENERATION, config(), weights(), null, DType.F32, DType.F32,
                    Optional.empty(), metrics, new KvBufferCacheSettings(), null, pool,
                    singleTensorParallelContext(), mock(TensorParallelCollectives.class), Optional.empty(), lighter);
        }

        private void project(Lighter lighter, TensorRef input, TensorRef weights, TensorRef output) {
            runChunks("deadlock-test", 0, 128, 64,
                    (offset, length) -> lighter.dotProductRows(output, input, weights,
                            0, 0, 64, offset, length, offset, GemmKernel.ROW, Threading.PROVIDER));
        }

        @Override
        protected io.teknek.reckoning.generator.EmbedInput loadInputWeights() {
            return null;
        }

        private static Config config() {
            return new Config(128, 64, 128, 1, 1, 1, 1.0e-6f, 128, 0,
                    List.of(1), ActivationFunction.Type.GELU, null, Map.of(), 64, null, null);
        }

        private static WeightLoader weights() {
            WeightLoader weights = mock(WeightLoader.class);
            when(weights.getModelDType()).thenReturn(DType.F32);
            return weights;
        }

        private static TensorParallelContext singleTensorParallelContext() {
            return new TensorParallelContext() {
                @Override
                public int rank() { return 0; }

                @Override
                public int size() { return 1; }
            };
        }
    }
}
