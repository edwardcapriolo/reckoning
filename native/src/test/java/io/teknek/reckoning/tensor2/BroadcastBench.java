package io.teknek.reckoning.tensor2;

import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import org.openjdk.jmh.annotations.Benchmark;
import org.openjdk.jmh.annotations.BenchmarkMode;
import org.openjdk.jmh.annotations.Fork;
import org.openjdk.jmh.annotations.Level;
import org.openjdk.jmh.annotations.Mode;
import org.openjdk.jmh.annotations.OutputTimeUnit;
import org.openjdk.jmh.annotations.Param;
import org.openjdk.jmh.annotations.Scope;
import org.openjdk.jmh.annotations.Setup;
import org.openjdk.jmh.annotations.State;
import org.openjdk.jmh.annotations.TearDown;
import org.openjdk.jmh.annotations.Warmup;

import java.lang.foreign.ValueLayout;
import java.util.Random;
import java.util.concurrent.TimeUnit;

/** Direct F32 Panama provider. Reuse resident tensors to isolate row traversal. */
@State(Scope.Thread)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.NANOSECONDS)
@Fork(value = 1)
@Warmup(iterations = 2)
public class BroadcastBench {
    @Param({"wide", "tail", "small", "gated", "vector"})
    public String shape;

    private TensorRef left;
    private TensorRef right;
    private TensorRef out;
    private Multiply request;
    private PanamaOps ops;

    @Setup
    public void setup() {
        int[][] dims = switch (shape) {
            case "wide" -> new int[][] {{1, 8, 64, 256}, {1, 1, 64, 256}};
            case "tail" -> new int[][] {{2, 4, 17, 33}, {1, 1, 17, 33}};
            case "small" -> new int[][] {{3, 7, 31}, {1, 7, 31}};
            case "gated" -> new int[][] {{1, 32, 128, 1}, {1, 1, 128, 17}};
            case "vector" -> new int[][] {{1, 4096}, {4096}};
            default -> throw new IllegalArgumentException(shape);
        };
        Lighter owner = new Lighter();
        left = owner.allocate(DType.F32, TensorShape.of(dims[0]));
        right = owner.allocate(DType.F32, TensorShape.of(dims[1]));
        fill(left, 17);
        fill(right, 29);
        request = new Multiply(left, right);
        out = owner.allocate(DType.F32, TensorShape.of(request.outputShape()));
        request.output(out);
        ops = new PanamaOps();
        if (!ops.multiply(request).isRight()) throw new AssertionError("unsupported");
        try (TensorRef expected = owner.allocate(DType.F32, TensorShape.of(request.outputShape()))) {
            Multiply reference = new Multiply(left, right);
            reference.output(expected);
            if (!new NaiveOps().multiply(reference).isRight()
                    || expected.memorySegment().mismatch(out.memorySegment()) != -1) {
                throw new AssertionError("different results for " + shape);
            }
        }
    }

    @Benchmark
    public float multiply() {
        if (!ops.multiply(request).isRight()) throw new AssertionError("unsupported");
        return out.memorySegment().get(ValueLayout.JAVA_FLOAT, 0L);
    }

    @TearDown
    public void close() {
        out.close();
        right.close();
        left.close();
    }

    private static void fill(TensorRef tensor, int seed) {
        Random random = new Random(seed);
        for (long i = 0; i < tensor.shape().size(); i++) {
            tensor.memorySegment().setAtIndex(ValueLayout.JAVA_FLOAT, i, random.nextFloat() - 0.5f);
        }
    }
}
