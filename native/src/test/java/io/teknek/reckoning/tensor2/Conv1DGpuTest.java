package io.teknek.reckoning.tensor2;

import io.dropwizard.metrics5.MetricRegistry;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import io.teknek.reckoning.tensor.operations.gpunative.GpuBufferAllocator;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;

class Conv1DGpuTest {
    @Test
    void gpuConv1dMatchesNaive() {
        GpuBufferAllocator deviceAllocator = availableAllocator();
        try (deviceAllocator) {
            Lighter lighter = new Lighter(new MetricRegistry(),
                    Map.of(TensorProviderKind.GPU, new GpuOps(), TensorProviderKind.NAIVE, new NaiveOps()));
            lighter.registerDeviceAllocator(deviceAllocator);
            try (TensorRef input = lighter.allocate(DType.F32, TensorShape.of(1, 1, 16));
                 TensorRef weight = lighter.allocate(DType.F32, TensorShape.of(2, 1, 3));
                 TensorRef gpuInput = fillGpu(lighter, input, 0.1f);
                 TensorRef gpuWeight = fillGpu(lighter, weight, -0.2f)) {
                Conv1D operation = new Conv1D().input(input).weight(weight).stride(2).padding(1);
                try (TensorRef expected = lighter.allocate(DType.F32, operation.outputShape())) {
                    new NaiveOps().conv1d(operation.output(expected));
                    try (TensorRef actualGpu = lighter.conv1d(new Conv1D().input(gpuInput).weight(gpuWeight)
                            .stride(2).padding(1));
                         TensorRef actual = lighter.to(actualGpu, "cpu")) {
                        for (int channel = 0; channel < actual.shape().dim(1); channel++) {
                            for (int time = 0; time < actual.shape().dim(2); time++) {
                                assertEquals(expected.get(0, channel, time), actual.get(0, channel, time), 1e-4f,
                                        "channel=" + channel + " time=" + time);
                            }
                        }
                    }
                }
            }
        }
    }

    private static TensorRef fillGpu(Lighter lighter, TensorRef tensor, float seed) {
        for (int index = 0; index < tensor.size(); index++) {
            int remaining = index;
            int[] coordinates = new int[tensor.dims()];
            for (int dimension = tensor.dims() - 1; dimension >= 0; dimension--) {
                coordinates[dimension] = remaining % tensor.shape().dim(dimension);
                remaining /= tensor.shape().dim(dimension);
            }
            tensor.set(seed + index * 0.03f, coordinates);
        }
        return lighter.to(tensor, "gpu");
    }

    private static GpuBufferAllocator availableAllocator() {
        try {
            GpuBufferAllocator allocator = new GpuBufferAllocator();
            try (GpuBufferAllocator.GpuBuffer ignored = allocator.allocateBuffer(8, false)) {
                return allocator;
            }
        } catch (Throwable failure) {
            Assumptions.assumeTrue(false, "WebGPU unavailable: " + failure);
            throw new AssertionError(failure);
        }
    }
}
