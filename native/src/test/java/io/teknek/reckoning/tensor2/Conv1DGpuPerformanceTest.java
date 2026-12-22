package io.teknek.reckoning.tensor2;

import io.dropwizard.metrics5.MetricRegistry;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import io.teknek.reckoning.tensor.operations.gpunative.GpuBufferAllocator;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** GPU performance characterization for the seven Wav2Vec2 Conv1D layers. */
class Conv1DGpuPerformanceTest {
    private static final int[] CHANNELS = {512, 512, 512, 512, 512, 512, 512};
    private static final int[] KERNELS = {10, 3, 3, 3, 3, 2, 2};
    private static final int[] STRIDES = {5, 2, 2, 2, 2, 2, 2};

    @Test
    void benchmarkGpuWav2Vec2Frontend() {
        int warmup = Integer.getInteger("conv1d.warmup", 10);
        int iterations = Integer.getInteger("conv1d.iterations", 100);
        int sampleCount = Integer.getInteger("conv1d.samples", 16_000);
        try (GpuBufferAllocator allocator = gpuAllocator()) {
            GpuOps ops = new GpuOps();
            try {
                Lighter lighter = new Lighter(new MetricRegistry(), Map.of(TensorProviderKind.GPU, ops));
                lighter.registerDeviceAllocator(allocator);
                try (TensorRef cpuInput = lighter.allocate(DType.F32, TensorShape.of(1, 1, sampleCount))) {
                    fill(cpuInput);
                    try (TensorRef input = lighter.to(cpuInput, "gpu")) {
                        List<Layer> layers = buildLayers(lighter);
                        try {
                            for (int layer = 0; layer < layers.size(); layer++) {
                                TensorRef layerInput = layerInput(lighter, input, layers, layer);
                                try {
                                    Stats stats = benchmarkSingle(lighter, layers.get(layer), layerInput,
                                            warmup, iterations);
                                    System.out.printf("provider=GPU layer=%d mean_ms=%.3f p50_ms=%.3f p95_ms=%.3f calls_s=%.1f%n",
                                            layer, stats.meanMs(), stats.p50Ms(), stats.p95Ms(), stats.callsPerSecond());
                                } finally {
                                    if (layerInput != input) layerInput.close();
                                }
                            }
                            Stats stack = benchmarkStack(lighter, layers, input, warmup, iterations);
                            System.out.printf("provider=GPU stack input=%s output=%s mean_ms=%.3f p50_ms=%.3f p95_ms=%.3f calls_s=%.1f%n",
                                    shape(input), java.util.Arrays.toString(stack.outputShape()), stack.meanMs(),
                                    stack.p50Ms(), stack.p95Ms(), stack.callsPerSecond());
                        } finally {
                            layers.forEach(Layer::close);
                        }
                    }
                }
            } finally {
                ops.close();
            }
        }
    }

    private static GpuBufferAllocator gpuAllocator() {
        try {
            GpuBufferAllocator allocator = new GpuBufferAllocator();
            try (GpuBufferAllocator.GpuBuffer ignored = allocator.allocateBuffer(8, false)) {
                return allocator;
            }
        } catch (Throwable failure) {
            Assumptions.assumeTrue(false, "GPU unavailable: " + failure);
            throw new AssertionError(failure);
        }
    }

    private static Stats benchmarkSingle(Lighter lighter, Layer layer, TensorRef input,
            int warmup, int iterations) {
        for (int i = 0; i < warmup; i++) close(lighter.conv1d(operation(layer, input)));
        long[] samples = new long[iterations];
        for (int i = 0; i < iterations; i++) {
            long start = System.nanoTime();
            close(lighter.conv1d(operation(layer, input)));
            samples[i] = System.nanoTime() - start;
        }
        return Stats.of(samples, shapeFor(layer, input));
    }

    private static Stats benchmarkStack(Lighter lighter, List<Layer> layers, TensorRef input,
            int warmup, int iterations) {
        for (int i = 0; i < warmup; i++) close(applyStack(lighter, layers, input));
        long[] samples = new long[iterations];
        for (int i = 0; i < iterations; i++) {
            long start = System.nanoTime();
            close(applyStack(lighter, layers, input));
            samples[i] = System.nanoTime() - start;
        }
        return Stats.of(samples, stackShape(input, layers));
    }

    private static TensorRef applyStack(Lighter lighter, List<Layer> layers, TensorRef input) {
        TensorRef current = input;
        for (Layer layer : layers) {
            TensorRef next = lighter.conv1d(operation(layer, current));
            if (current != input) current.close();
            current = next;
        }
        return current;
    }

    private static Conv1D operation(Layer layer, TensorRef input) {
        return new Conv1D().input(input).weight(layer.weight()).stride(layer.stride()).groups(1);
    }

    private static List<Layer> buildLayers(Lighter lighter) {
        List<Layer> layers = new ArrayList<>();
        int inputChannels = 1;
        for (int i = 0; i < CHANNELS.length; i++) {
            try (TensorRef cpuWeight = lighter.allocate(DType.F32,
                    TensorShape.of(CHANNELS[i], inputChannels, KERNELS[i]))) {
                fill(cpuWeight);
                layers.add(new Layer(lighter.to(cpuWeight, "gpu"), STRIDES[i], KERNELS[i]));
            }
            inputChannels = CHANNELS[i];
        }
        return layers;
    }

    private static void close(TensorRef value) {
        if (value != null) value.close();
    }

    private static TensorRef layerInput(Lighter lighter, TensorRef input, List<Layer> layers, int index) {
        TensorRef current = input;
        for (int i = 0; i < index; i++) {
            TensorRef next = lighter.conv1d(operation(layers.get(i), current));
            if (current != input) current.close();
            current = next;
        }
        return current;
    }

    private static int[] shapeFor(Layer layer, TensorRef input) {
        return new int[] {input.shape().dim(0), layer.weight().shape().dim(0),
                (input.shape().dim(2) - layer.kernel()) / layer.stride() + 1};
    }

    private static int[] stackShape(TensorRef input, List<Layer> layers) {
        int length = input.shape().dim(2);
        for (Layer layer : layers) length = (length - layer.kernel()) / layer.stride() + 1;
        return new int[] {input.shape().dim(0), layers.get(layers.size() - 1).weight().shape().dim(0), length};
    }

    private static String shape(TensorRef tensor) {
        return java.util.Arrays.toString(tensor.shape().shapeArray());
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

    private record Layer(TensorRef weight, int stride, int kernel) implements AutoCloseable {
        @Override public void close() { weight.close(); }
    }

    private record Stats(double meanMs, double p50Ms, double p95Ms, double callsPerSecond,
            int[] outputShape) {
        static Stats of(long[] samples, int[] outputShape) {
            long[] sorted = samples.clone();
            java.util.Arrays.sort(sorted);
            long total = 0;
            for (long sample : samples) total += sample;
            double seconds = total / 1_000_000_000.0;
            return new Stats(total / 1_000_000.0 / samples.length,
                    sorted[index(sorted.length, .50)] / 1_000_000.0,
                    sorted[index(sorted.length, .95)] / 1_000_000.0,
                    samples.length / seconds, outputShape);
        }
        private static int index(int length, double fraction) {
            return Math.min(length - 1, Math.max(0, (int) Math.ceil(length * fraction) - 1));
        }
    }
}
