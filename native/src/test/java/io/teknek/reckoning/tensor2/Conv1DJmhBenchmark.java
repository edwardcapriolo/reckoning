package io.teknek.reckoning.tensor2;

import io.dropwizard.metrics5.MetricRegistry;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import org.openjdk.jmh.annotations.Benchmark;
import org.openjdk.jmh.annotations.BenchmarkMode;
import org.openjdk.jmh.annotations.Fork;
import org.openjdk.jmh.annotations.Level;
import org.openjdk.jmh.annotations.Measurement;
import org.openjdk.jmh.annotations.Mode;
import org.openjdk.jmh.annotations.OutputTimeUnit;
import org.openjdk.jmh.annotations.Param;
import org.openjdk.jmh.annotations.Scope;
import org.openjdk.jmh.annotations.Setup;
import org.openjdk.jmh.annotations.State;
import org.openjdk.jmh.annotations.TearDown;
import org.openjdk.jmh.annotations.Warmup;
import org.openjdk.jmh.infra.Blackhole;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;

/** JMH benchmark for a reusable Wav2Vec2 Conv1D stack. */
@State(Scope.Benchmark)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
@Warmup(iterations = 5, time = 1)
@Measurement(iterations = 10, time = 1)
@Fork(2)
public class Conv1DJmhBenchmark {
    private static final int[] CHANNELS = {512, 512, 512, 512, 512, 512, 512};
    private static final int[] KERNELS = {10, 3, 3, 3, 3, 2, 2};
    private static final int[] STRIDES = {5, 2, 2, 2, 2, 2, 2};

    @Param({"PANAMA", "SIMD"})
    private String provider;

    private Lighter lighter;
    private NativeOps nativeOps;
    private TensorRef input;
    private List<Layer> layers;

    @Setup(Level.Trial)
    public void setup() {
        TensorOps ops;
        if ("SIMD".equals(provider)) {
            nativeOps = new NativeOps();
            ops = nativeOps;
            lighter = new Lighter(new MetricRegistry(), Map.of(TensorProviderKind.SIMD, ops));
        } else {
            ops = new PanamaOps();
            lighter = new Lighter(new MetricRegistry(), Map.of(TensorProviderKind.PANAMA, ops));
        }
        input = lighter.allocate(DType.F32, TensorShape.of(1, 1, 16_000));
        fill(input);
        layers = buildLayers();
    }

    @TearDown(Level.Trial)
    public void tearDown() {
        layers.forEach(Layer::close);
        input.close();
        if (nativeOps != null) nativeOps.close();
    }

    @Benchmark
    public void stack(Blackhole blackhole) {
        TensorRef current = input;
        for (Layer layer : layers) {
            TensorRef next = layer.plan().forward(current);
            if (current != input) current.close();
            current = next;
        }
        blackhole.consume(current.get(0, 0, 0));
        current.close();
    }

    private List<Layer> buildLayers() {
        List<Layer> result = new ArrayList<>();
        int inputChannels = 1;
        for (int i = 0; i < CHANNELS.length; i++) {
            TensorRef weight = lighter.allocate(DType.F32,
                    TensorShape.of(CHANNELS[i], inputChannels, KERNELS[i]));
            fill(weight);
            result.add(new Layer(new Conv1DPrepared(lighter, weight, STRIDES[i], 0, 1, 1)));
            inputChannels = CHANNELS[i];
        }
        return result;
    }

    private static void fill(TensorRef tensor) {
        int[] coordinates = new int[tensor.dims()];
        for (int index = 0; index < tensor.size(); index++) {
            int remaining = index;
            for (int dimension = tensor.dims() - 1; dimension >= 0; dimension--) {
                coordinates[dimension] = remaining % tensor.shape().dim(dimension);
                remaining /= tensor.shape().dim(dimension);
            }
            tensor.set((index % 127 - 63) / 127.0f, coordinates);
        }
    }

    private record Layer(Conv1DPrepared plan) implements AutoCloseable {
        @Override
        public void close() {
            plan.close();
        }
    }
}
