package io.teknek.reckoning.tensor.operations.gpunative;

import java.util.concurrent.atomic.AtomicBoolean;

/** Owns temporary native GPU buffers for one synchronously completed operation. */
public final class GpuOperationContext implements AutoCloseable {
    private static final int PARAMS_SIZE = 16 * Integer.BYTES;
    private static final int INPUT_SCRATCH_SIZE = 1 << 24;
    private static final int RESULT_SCRATCH_SIZE = 1 << 24;

    private final long scratchId;
    private final AtomicBoolean closed = new AtomicBoolean();

    private GpuOperationContext(long scratchId) {
        this.scratchId = scratchId;
    }

    public static GpuOperationContext create() {
        long scratchId = NativeGPU.register_scratch_buffers(
                PARAMS_SIZE, INPUT_SCRATCH_SIZE, RESULT_SCRATCH_SIZE);
        if (scratchId < 0) {
            throw new IllegalStateException("GPU operation context allocation failed");
        }
        return new GpuOperationContext(scratchId);
    }

    public long scratchId() {
        if (closed.get()) throw new IllegalStateException("GPU operation context is closed");
        return scratchId;
    }

    @Override
    public void close() {
        if (closed.compareAndSet(false, true)) {
            NativeGPU.unregister_scratch_buffers(scratchId);
        }
    }
}
