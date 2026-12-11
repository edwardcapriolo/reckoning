package io.teknek.reckoning.tensor2;

import com.google.common.base.Preconditions;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.AbstractTensor;
import io.teknek.reckoning.tensor.ReadableTensor;
import io.teknek.reckoning.tensor.TensorShape;
import io.teknek.reckoning.tensor.impl.Q4ByteBufferTensor;
import io.teknek.reckoning.tensor.impl.Q8ByteBufferTensor;
import io.teknek.dysfx.exception.UnreachableException;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicReference;

public class TensorRef implements AutoCloseable, ReadableTensor {

    private final AtomicReference<TensorRefState> state;
    private final TensorRef parent;
    private final Runnable closeAction;

    TensorRef(TensorRefState state) {
        this(state, null, () -> {
        });
    }

    TensorRef(TensorRefState state, TensorRef parent) {
        this(state, parent, () -> {
        });
    }

    private TensorRef(TensorRefState state, TensorRef parent, Runnable closeAction) {
        this.state = new AtomicReference<>(state);
        this.parent = parent;
        this.closeAction = closeAction;
    }

    public static TensorRef borrowed(AbstractTensor tensor) {
        Map<String, TensorRef> sidecars = switch (tensor) {
            case Q8ByteBufferTensor q8 -> Map.of(Q8Layout.SCALE_SIDECAR, borrowed(q8.getBlockF()));
            case Q4ByteBufferTensor q4 -> Map.of(Q4Layout.SCALE_SIDECAR, borrowed(q4.getBlockF()));
            default -> Map.of();
        };
        return borrowed(tensor, sidecars);
    }

    /** Wraps an existing tensor and releases it when this ref is closed. */
    public static TensorRef owned(AbstractTensor tensor) {
        Map<String, TensorRef> sidecars = switch (tensor) {
            case Q8ByteBufferTensor q8 -> Map.of(Q8Layout.SCALE_SIDECAR, borrowed(q8.getBlockF()));
            case Q4ByteBufferTensor q4 -> Map.of(Q4Layout.SCALE_SIDECAR, borrowed(q4.getBlockF()));
            default -> Map.of();
        };
        TensorRef ref = borrowed(tensor, sidecars);
        return new TensorRef(ref.state.get(), null, tensor::close);
    }

    /** Creates a read-only TensorRef directly over mapped safetensor storage. */
    public static TensorRef mapped(MemorySegment payload, TensorShape shape, DType dType, int stride,
            Map<String, TensorRef> sidecars) {
        return mapped(payload, 0, payload.byteSize(), shape, dType, stride, sidecars);
    }

    public static TensorRef mapped(MemorySegment payload, long payloadOffset, long payloadLength,
            TensorShape shape, DType dType, int stride, Map<String, TensorRef> sidecars) {
        Objects.requireNonNull(payload, "payload");
        Objects.requireNonNull(shape, "shape");
        Objects.requireNonNull(dType, "dType");
        return new TensorRef(new TensorRefState(LeaseState.USED, null,
                new MappedTensor(payload, payloadOffset, payloadLength, shape, dType, sidecars), shape, dType, stride,
                        0, TensorLayouts.strides(shape, stride), "cpu", sidecars, true, null));
    }

    /** Creates a read-only TensorRef over an existing mapped safetensor buffer. */
    public static TensorRef mapped(ByteBuffer payload, TensorShape shape, DType dType, int stride,
            Map<String, TensorRef> sidecars) {
        return mapped(payload, 0, payload.remaining(), shape, dType, stride, sidecars);
    }

    public static TensorRef mapped(ByteBuffer payload, int payloadOffset, int payloadLength,
            TensorShape shape, DType dType, int stride, Map<String, TensorRef> sidecars) {
        Objects.requireNonNull(payload, "payload");
        Objects.requireNonNull(shape, "shape");
        Objects.requireNonNull(dType, "dType");
        return new TensorRef(new TensorRefState(LeaseState.USED, null,
                new MappedTensor(payload, payloadOffset, payloadLength, shape, dType, sidecars), shape, dType, stride,
                        0, TensorLayouts.strides(shape, stride), "cpu", sidecars, true, null));
    }

    private static TensorRef borrowed(AbstractTensor tensor, Map<String, TensorRef> sidecars) {
        return new TensorRef(new TensorRefState(LeaseState.USED, null, new Tensor() {
            @Override
            public float get(int... dims) {
                return tensor.get(dims);
            }

            @Override
            public float get(int row, int column) {
                return tensor.get(row, column);
            }

            @Override
            public void set(float v, int row, int column) {
                tensor.set(v, row, column);
            }

            @Override
            public void set(float v, int... dims) {
                tensor.set(v, dims);
            }

            @Override
            public MemorySegment getMemorySegment() {
                return tensor.getMemorySegment();
            }

            @Override
            public int getMemorySegmentOffset(int offset) {
                return tensor.getMemorySegmentOffset(offset);
            }
        }, tensor.shape(), tensor.dType(), tensor.getStride(), 0,
                TensorLayouts.strides(tensor.shape(), tensor.getStride()), "cpu", sidecars, true, null));
    }

    private static final class MappedTensor extends Tensor {
        private final ByteBuffer payload;
        private final int payloadOffset;
        private final MemorySegment segment;
        private final long segmentOffset;
        private final MemorySegment memorySegment;
        private final TensorShape shape;
        private final DType dType;
        private final TensorRef scaleSidecar;

        private MappedTensor(MemorySegment payload, TensorShape shape, DType dType) {
            this(payload, 0, payload.byteSize(), shape, dType, Map.of());
        }

        private MappedTensor(MemorySegment payload, long payloadOffset, long payloadLength,
                TensorShape shape, DType dType, Map<String, TensorRef> sidecars) {
            this.payload = null;
            this.payloadOffset = 0;
            this.segment = payload;
            this.segmentOffset = payloadOffset;
            this.memorySegment = payload.asSlice(payloadOffset, payloadLength);
            this.shape = shape;
            this.dType = dType;
            this.scaleSidecar = sidecars.get(dType == DType.I8
                    ? Q8Layout.SCALE_SIDECAR : Q4Layout.SCALE_SIDECAR);
        }

        private MappedTensor(ByteBuffer payload, TensorShape shape, DType dType) {
            this(payload, 0, payload.remaining(), shape, dType, Map.of());
        }

        private MappedTensor(ByteBuffer payload, int payloadOffset, int payloadLength,
                TensorShape shape, DType dType, Map<String, TensorRef> sidecars) {
            this.payload = payload.order(ByteOrder.LITTLE_ENDIAN);
            this.payloadOffset = payloadOffset;
            this.segment = null;
            this.segmentOffset = 0;
            this.memorySegment = MemorySegment.ofBuffer(payload).asSlice(payloadOffset, payloadLength);
            this.shape = shape;
            this.dType = dType;
            this.scaleSidecar = sidecars.get(dType == DType.I8
                    ? Q8Layout.SCALE_SIDECAR : Q4Layout.SCALE_SIDECAR);
        }

        @Override
        public float get(int... dims) {
            return getAt(shape.getOffset(dims));
        }

        @Override
        public float get(int row, int column) {
            return getAt(shape.getOffset(row, column));
        }

        private float getAt(int offset) {
            long byteOffset = switch (dType) {
                case Q4 -> q4ByteOffset(offset);
                case F32 -> offset * 4L;
                default -> offset * (long) dType.size();
            };
            if (payload != null) {
                return switch (dType) {
                    case F32 -> payload.getFloat(Math.toIntExact(payloadOffset + byteOffset));
                    case BF16 -> io.teknek.reckoning.math.FloatConversions.bFloat16ToFloat32(
                            payload.getShort(Math.toIntExact(payloadOffset + byteOffset)));
                    case F16 -> Float.float16ToFloat(
                            payload.getShort(Math.toIntExact(payloadOffset + byteOffset)));
                    case I8 -> i8Value(offset, payload.get(Math.toIntExact(payloadOffset + byteOffset)));
                    case Q4 -> q4Value(offset, payload.get(Math.toIntExact(payloadOffset + byteOffset)));
                    default -> throw new UnsupportedOperationException("Mapped scalar reads do not support " + dType);
                };
            }
            return switch (dType) {
                case F32 -> segment.get(ValueLayout.JAVA_FLOAT_UNALIGNED, segmentOffset + byteOffset);
                case BF16 -> io.teknek.reckoning.math.FloatConversions.bFloat16ToFloat32(
                        segment.get(ValueLayout.JAVA_SHORT_UNALIGNED, segmentOffset + byteOffset));
                case F16 -> Float.float16ToFloat(
                        segment.get(ValueLayout.JAVA_SHORT_UNALIGNED, segmentOffset + byteOffset));
                case I8 -> i8Value(offset, segment.get(ValueLayout.JAVA_BYTE, segmentOffset + byteOffset));
                case Q4 -> q4Value(offset, segment.get(ValueLayout.JAVA_BYTE, segmentOffset + byteOffset));
                default -> throw new UnsupportedOperationException("Mapped scalar reads do not support " + dType);
            };
        }

        private float q4Value(int offset, byte packed) {
            if (scaleSidecar == null) {
                throw new UnsupportedOperationException("Scalar Q4 reads require a Q4 scale sidecar");
            }
            int nibble = offset % Q4Layout.BLOCK_SIZE < Q4Layout.HALF_BLOCK
                    ? packed & 0x0F : (packed >>> 4) & 0x0F;
            int row = shape.dims() == 2 ? Math.toIntExact(offset / shape.last()) : 0;
            int column = shape.dims() == 2 ? Math.toIntExact(offset % shape.last()) : Math.toIntExact(offset);
            return (nibble - 8) * scaleSidecar.get(row, column / Q4Layout.BLOCK_SIZE);
        }

        private float i8Value(int offset, byte value) {
            if (scaleSidecar == null) {
                throw new UnsupportedOperationException("Scalar I8 reads require an I8 scale sidecar");
            }
            int row = shape.dims() == 2 ? Math.toIntExact(offset / shape.last()) : 0;
            int column = shape.dims() == 2 ? Math.toIntExact(offset % shape.last()) : Math.toIntExact(offset);
            return value * scaleSidecar.get(row, column / Q8Layout.BLOCK_SIZE);
        }

        private static int q4ByteOffset(int offset) {
            return (offset / Q4Layout.BLOCK_SIZE) * Q4Layout.HALF_BLOCK
                    + offset % Q4Layout.HALF_BLOCK;
        }

        @Override
        public void set(float value, int row, int column) {
            throw new UnsupportedOperationException("Mapped model weights are read-only");
        }

        @Override
        public void set(float value, int... dims) {
            throw new UnsupportedOperationException("Mapped model weights are read-only");
        }

        @Override
        public MemorySegment getMemorySegment() {
            return memorySegment;
        }

        @Override
        public int getMemorySegmentOffset(int offset) {
            return dType == DType.Q4 ? offset / 2 : offset * dType.size();
        }
    }

    private TensorRefState requireOpen() {
        TensorRefState current = state.get();
        if (current.leaseState() != LeaseState.USED) {
            throw new UnreachableException("Tensor is closed");
        }
        if (parent != null) {
            parent.requireOpen();
        }
        return current;
    }

    /** Returns a zero-copy borrowed view tied to this ref's lifetime. */
    public TensorRef slice(int... dims) {
        TensorRefState source = requireOpen();
        Preconditions.checkArgument(dims.length < source.shape().dims(),
                "Too many dimensions specified for tensor");
        int[] sourceShape = source.shape().shapeArray();
        for (int i = 0; i < dims.length; i++) {
            Preconditions.checkArgument(dims[i] >= 0 && dims[i] < sourceShape[i],
                    "Slice dimension %s is out of bounds", dims[i]);
        }

        TensorShape childShape = source.shape().slice(dims.length);
        int[] baseCoordinates = java.util.Arrays.copyOf(dims, sourceShape.length);
        Map<String, TensorRef> childSidecars = new java.util.HashMap<>();
        for (Map.Entry<String, TensorRef> sidecar : source.sidecars().entrySet()) {
            childSidecars.put(sidecar.getKey(), sidecar.getValue().slice(dims));
        }
        Tensor childTensor = new Tensor() {
            private int[] coordinates(int... localDims) {
                Preconditions.checkArgument(localDims.length == childShape.dims(),
                        "Expected %s dimensions", childShape.dims());
                int localStart = source.shape().dims() - dims.length == 1 && childShape.dims() == 2 ? 1 : 0;
                int[] full = new int[dims.length + localDims.length - localStart];
                System.arraycopy(dims, 0, full, 0, dims.length);
                System.arraycopy(localDims, localStart, full, dims.length, localDims.length - localStart);
                return full;
            }

            @Override
            public float get(int... localDims) {
                TensorRef.this.requireOpen();
                return source.underlying().get(coordinates(localDims));
            }

            @Override
            public float get(int row, int column) {
                TensorRef.this.requireOpen();
                return source.underlying().get(coordinates(row, column));
            }

            @Override
            public void set(float value, int row, int column) {
                TensorRef.this.requireOpen();
                source.underlying().set(value, coordinates(row, column));
            }

            @Override
            public void set(float value, int... localDims) {
                TensorRef.this.requireOpen();
                source.underlying().set(value, coordinates(localDims));
            }

            @Override
            public MemorySegment getMemorySegment() {
                TensorRef.this.requireOpen();
                return source.underlying().getMemorySegment();
            }

            @Override
            public int getMemorySegmentOffset(int offset) {
                TensorRef.this.requireOpen();
                int[] localCoordinates = TensorLayouts.coordinates(childShape, offset);
                return source.underlying().getMemorySegmentOffset(
                        source.shape().getOffset(coordinates(localCoordinates)));
            }

            /**
             * Returns the backing tensor's opaque device handle. A view does not own storage;
             * returning the default zero handle would cause a GPU operation to be rejected and
             * leave its output unchanged.
             */
            @Override
            long deviceHandle() {
                return TensorRef.this.deviceHandle();
            }
        };
        int[] childStrides = slicedStrides(source.strides(), dims.length, childShape);
        TensorRefState childState = new TensorRefState(LeaseState.USED, null, childTensor, childShape,
                source.dType(), rowStride(childShape, childStrides), storageElementOffset(baseCoordinates), childStrides,
                source.device(), childSidecars, source.canonicalQuantizedLayout(), source);
        return new TensorRef(childState, this);
    }

    TensorRef columnView(int columnOffset, int columnLength) {
        TensorRefState source = requireOpen();
        TensorShape childShape = TensorShape.of(source.shape().first(), columnLength);
        Tensor childTensor = new Tensor() {
            @Override
            public float get(int... dims) {
                TensorRef.this.requireOpen();
                Preconditions.checkArgument(dims.length == 2, "Column view requires row and column");
                return source.underlying().get(dims[0], columnOffset + dims[1]);
            }

            @Override
            public float get(int row, int column) {
                TensorRef.this.requireOpen();
                return source.underlying().get(row, columnOffset + column);
            }

            @Override
            public void set(float value, int row, int column) {
                TensorRef.this.requireOpen();
                source.underlying().set(value, row, columnOffset + column);
            }

            @Override
            public void set(float value, int... dims) {
                Preconditions.checkArgument(dims.length == 2, "Column view requires row and column");
                set(value, dims[0], dims[1]);
            }

            @Override
            public MemorySegment getMemorySegment() {
                TensorRef.this.requireOpen();
                return source.underlying().getMemorySegment();
            }

            @Override
            public int getMemorySegmentOffset(int offset) {
                TensorRef.this.requireOpen();
                int row = offset / columnLength;
                int column = offset % columnLength;
                int sourceOffset = source.shape().getOffset(row, columnOffset + column);
                return source.underlying().getMemorySegmentOffset(sourceOffset);
            }

            /**
             * Returns the backing tensor's opaque device handle. A view does not own storage;
             * returning the default zero handle would cause a GPU operation to be rejected and
             * leave its output unchanged.
             */
            @Override
            long deviceHandle() {
                return TensorRef.this.deviceHandle();
            }
        };
        int[] sourceStrides = source.strides();
        int[] childStrides = new int[] { sourceStrides[0], sourceStrides[1] };
        TensorRefState childState = new TensorRefState(LeaseState.USED, null, childTensor, childShape,
                source.dType(), rowStride(childShape, childStrides), storageElementOffset(0, columnOffset),
                childStrides, source.device(), Map.of(), source.canonicalQuantizedLayout(), source);
        return new TensorRef(childState, this);
    }

    private static int[] slicedStrides(int[] sourceStrides, int dimensionsSliced, TensorShape childShape) {
        int remaining = sourceStrides.length - dimensionsSliced;
        if (remaining == 1 && childShape.dims() == 2) {
            int lastStride = sourceStrides[sourceStrides.length - 1];
            return new int[] { lastStride, lastStride };
        }
        return java.util.Arrays.copyOfRange(sourceStrides, dimensionsSliced, sourceStrides.length);
    }

    private static int stride(TensorShape shape) {
        return shape.first() > 1 && shape.dims() == 2 ? shape.getOffset(1, 0) : 0;
    }

    private static int rowStride(TensorShape shape, int[] strides) {
        return shape.dims() == 2 ? strides[0] : 0;
    }

    static TensorRef createView(TensorRef source, TensorShape shape, int[] strides, int storageOffset,
            java.util.function.Function<int[], int[]> sourceCoordinates, Map<String, TensorRef> sidecars,
            boolean canonicalQuantizedLayout) {
        TensorRefViewTensor tensor = new TensorRefViewTensor(source, shape, sourceCoordinates);
        int rowStride = rowStride(shape, strides);
        TensorRefState state = new TensorRefState(LeaseState.USED, null, tensor, shape, source.dType(), rowStride,
                storageOffset, strides, source.device(), sidecars, canonicalQuantizedLayout, source.state.get());
        return new TensorRef(state, source);
    }

    Tensor underlying() {
        return requireOpen().underlying();
    }

    public DType dType() {
        return requireOpen().dType();
    }

    /** Returns the logical device owning this tensor. */
    public String device() {
        return requireOpen().device();
    }

    public int stride() {
        return requireOpen().stride();
    }

    /** Returns the logical element stride of the requested dimension. */
    public int stride(int dimension) {
        TensorRefState current = requireOpen();
        Preconditions.checkArgument(dimension >= 0 && dimension < current.shape().dims(),
                "Stride dimension is out of bounds");
        return current.strides()[dimension];
    }

    /** Returns a copy of the logical element strides for every dimension. */
    public int[] strides() {
        return requireOpen().strides();
    }

    /** Returns the logical element offset into the root allocation for a dense view coordinate. */
    int storageElementOffset(int... coordinates) {
        TensorRefState current = requireOpen();
        Preconditions.checkArgument(!current.shape().isSparse(), "Storage offsets for sparse views are unsupported");
        Preconditions.checkArgument(coordinates.length == current.shape().dims(),
                "Expected %s coordinates", current.shape().dims());
        if (parent == null) {
            return current.shape().getOffset(coordinates);
        }
        long offset = current.storageOffset();
        int[] strides = current.strides();
        for (int dimension = 0; dimension < coordinates.length; dimension++) {
            Preconditions.checkArgument(coordinates[dimension] >= 0
                            && coordinates[dimension] < current.shape().dim(dimension),
                    "Coordinate is out of bounds for dimension %s", dimension);
            offset += (long) coordinates[dimension] * strides[dimension];
        }
        return Math.toIntExact(offset);
    }

    /** Returns whether logical row-major iteration matches the resident storage layout. */
    public boolean isContiguous() {
        TensorRefState current = requireOpen();
        return TensorLayouts.isContiguous(current.shape(), current.strides());
    }

    /** True when values along the final logical dimension occupy adjacent storage elements. */
    public boolean isLastDimensionContiguous() {
        TensorRefState current = requireOpen();
        return current.strides()[current.shape().dims() - 1] == 1;
    }

    /** True when quantized payload and scale sidecar still use the provider's canonical block layout. */
    public boolean hasCanonicalQuantizedLayout() {
        return requireOpen().canonicalQuantizedLayout();
    }

    boolean isView() {
        requireOpen();
        return parent != null;
    }

    /** Returns the opaque device handle, or {@code 0} for CPU-backed storage. */
    public long deviceHandle() {
        return underlying().deviceHandle();
    }

    public TensorRef sidecar(String name) {
        TensorRefState current = requireOpen();
        TensorRef sidecar = current.sidecars().get(name);
        if (sidecar != null || parent == null) {
            return sidecar;
        }
        if ((current.dType() == DType.Q4 || current.dType() == DType.I8)
                && !current.canonicalQuantizedLayout()) {
            return null;
        }
        return parent.sidecar(name);
    }

    public MemorySegment memorySegment() {
        return underlying().getMemorySegment();
    }

    public int memorySegmentOffset(int offset) {
        return underlying().getMemorySegmentOffset(offset);
    }

    public TensorShape getShape(){
        return requireOpen().shape();
    }
    public TensorShape shape(){
        return requireOpen().shape();
    }

    @Override
    public long size() {
        return shape().size();
    }

    public int dims() {
        return shape().dims();
    }

    public float get(int... dims) {
        return underlying().get(dims);
    }

    public float get(int row, int column) {
        return underlying().get(row, column);
    }

    public void set(float value, int... dims) {
        underlying().set(value, dims);
    }

    public void set(float value, int row, int column) {
        underlying().set(value, row, column);
    }

    /** The caller is done with the object and can be retuned to the pool */
    @Override
    public void close() {
        TensorRefState current = requireOpen();
        TensorRefState closed = TensorRefState.closed(current);
        if (!state.compareAndSet(current, closed)) {
            throw new UnreachableException("Double close on tensor");
        }
        current.sidecars().values().forEach(TensorRef::close);
        if (current.allocator() != null) {
            current.allocator().close(current);
        }
        closeAction.run();
    }
}
