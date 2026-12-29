package io.teknek.reckoning.tensor2;

import com.google.common.base.Preconditions;
import io.dropwizard.metrics5.MetricName;
import io.dropwizard.metrics5.MetricRegistry;
import io.dropwizard.metrics5.Timer;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import io.teknek.dysfx.Either;

import java.util.EnumMap;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.nio.ByteBuffer;
import java.lang.foreign.MemorySegment;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.ForkJoinTask;
import java.util.function.Consumer;

public class Lighter {

    public static final String TENSOR_OP_KEY = "tensor_ops";
    public static final String TENSOR_TYPE = "tensor_type";
    public static final String LENGTH = "length";


    private final Allocator allocator = new Allocator();
    private final BroadcastMultiplyTuner broadcastMultiplyTuner;
    private final MetricRegistry metricRegistry;
    private final ForkJoinPool providerPool;
    //something like this must be initialized  so later we can pick the right one
    private final EnumMap<TensorProviderKind, TensorOps> tensorOperations = new EnumMap<>(TensorProviderKind.class);
    private final EnumMap<TensorProviderKind, CompositeOpsProvider> compositeOperations =
            new EnumMap<>(TensorProviderKind.class);
    private volatile Consumer<ProviderEvent> providerObserver = ignored -> { };

    public record ProviderEvent(String operation, TensorProviderKind kind, boolean supported,
            DType outputType, DType inputType, DType weightType, Map<String, String> tags) {
        public ProviderEvent {
            java.util.Objects.requireNonNull(operation, "operation");
            java.util.Objects.requireNonNull(kind, "kind");
            tags = Collections.unmodifiableMap(new LinkedHashMap<>(java.util.Objects.requireNonNull(tags, "tags")));
        }
    }

    public record ProviderSelection(Lighter lighter, Map<TensorProviderKind, TensorOps> providers) {
        public ProviderSelection {
            java.util.Objects.requireNonNull(lighter, "lighter");
            providers = Collections.unmodifiableMap(new LinkedHashMap<>(java.util.Objects.requireNonNull(providers,
                    "providers")));
        }
    }

    public record ProviderChoice(Lighter lighter, TensorProviderKind kind) {
        public ProviderChoice {
            java.util.Objects.requireNonNull(lighter, "lighter");
            java.util.Objects.requireNonNull(kind, "kind");
        }
    }

    public Lighter(){
        this(new MetricRegistry());
    }

    public Lighter(MetricRegistry metricRegistry){
        this(metricRegistry, ForkJoinPool.commonPool());
    }

    public Lighter(MetricRegistry metricRegistry, ForkJoinPool providerPool){
        this(metricRegistry, providerPool, Map.of(
                TensorProviderKind.PANAMA, new PanamaOps(providerPool)
        ));
    }

    public Lighter(MetricRegistry metricRegistry, Map<TensorProviderKind, TensorOps> tensorOperations){
        this(metricRegistry, ForkJoinPool.commonPool(), tensorOperations);
    }

    public Lighter(MetricRegistry metricRegistry, ForkJoinPool providerPool,
            Map<TensorProviderKind, TensorOps> tensorOperations){
        this.metricRegistry = metricRegistry;
        this.broadcastMultiplyTuner = new BroadcastMultiplyTuner(metricRegistry);
        this.providerPool = java.util.Objects.requireNonNull(providerPool, "providerPool");
        tensorOperations.forEach(this::putTensorOperations);
    }

    public ForkJoinPool providerPool() {
        return providerPool;
    }

    public void putTensorOperations(TensorProviderKind kind, TensorOps ops) {
        tensorOperations.put(java.util.Objects.requireNonNull(kind, "kind"),
                java.util.Objects.requireNonNull(ops, "ops"));
        if (ops instanceof CompositeOpsProvider composite) {
            compositeOperations.put(kind, composite);
        } else {
            compositeOperations.remove(kind);
        }
    }

    /** Creates a zero-copy view described by {@code operation}. */
    public TensorRef view(RowView operation) {
        Objects.requireNonNull(operation, "operation");
        TensorRef source = Objects.requireNonNull(operation.source(), "source");
        Preconditions.checkArgument(source.dims() == 2, "RowView requires a rank-2 source");
        Preconditions.checkArgument(source.dType() == DType.F32 || source.dType() == DType.BF16,
                "RowView currently supports only F32 and BF16 tensors");
        Preconditions.checkArgument(source.sidecar(Q4Layout.SCALE_SIDECAR) == null
                        && source.sidecar(Q8Layout.SCALE_SIDECAR) == null,
                "RowView does not support quantized sidecars");
        Preconditions.checkArgument(operation.columnOffset() >= 0 && operation.columnLength() >= 0
                        && operation.columnOffset() + operation.columnLength() <= source.shape().last(),
                "RowView column range is out of bounds");
        return source.columnView(operation.columnOffset(), operation.columnLength());
    }

    /** Creates a zero-copy to view when the source strides permit the requested shape. */
    public TensorRef view(ReshapeView operation) {
        Objects.requireNonNull(operation, "operation");
        TensorRef source = Objects.requireNonNull(operation.source(), "source");
        TensorShape targetShape = Objects.requireNonNull(operation.shape(), "shape");
        Preconditions.checkArgument(!source.shape().isSparse() && !targetShape.isSparse(),
                "Reshape views do not support sparse tensors");
        int[] viewStrides = TensorLayouts.reshapeStrides(source.shape(), source.strides(), targetShape);
        Map<String, TensorRef> sidecars = Map.of();
        boolean canonicalQuantizedLayout = source.hasCanonicalQuantizedLayout();
        if (source.dType() == DType.Q4 || source.dType() == DType.I8) {
            TensorShape targetScaleShape = quantizedScaleShape(source.dType(), targetShape);
            TensorRef sourceScale = quantizedScale(source);
            canonicalQuantizedLayout &= targetScaleShape != null && sourceScale != null;
            if (canonicalQuantizedLayout) {
                TensorRef scaleView = view(new ReshapeView().source(sourceScale).shape(targetScaleShape));
                sidecars = Map.of(quantizedScaleName(source.dType()), scaleView);
            }
        }
        java.util.function.Function<int[], int[]> sourceCoordinates = coordinates ->
                TensorLayouts.coordinates(source.shape(), targetShape.getOffset(coordinates));
        int[] origin = sourceCoordinates.apply(new int[targetShape.dims()]);
        return TensorRef.createView(source, targetShape, viewStrides, source.storageElementOffset(origin),
                sourceCoordinates, sidecars, canonicalQuantizedLayout);
    }

    /** Creates a zero-copy view with a singleton dimension inserted at dimension zero. */
    public TensorRef view(UnsqueezeView operation) {
        Objects.requireNonNull(operation, "operation");
        TensorRef source = Objects.requireNonNull(operation.source(), "source");
        Preconditions.checkArgument(operation.dimension() == 0,
                "Unsqueeze currently supports only dimension 0");
        Preconditions.checkArgument(!source.shape().isSparse(),
                "Unsqueeze views do not support sparse tensors");
        Preconditions.checkArgument(source.sidecar(Q4Layout.SCALE_SIDECAR) == null
                        && source.sidecar(Q8Layout.SCALE_SIDECAR) == null,
                "Unsqueeze views do not support quantized sidecars");

        int[] dimensions = source.shape().shapeArray();
        int[] targetDimensions = new int[dimensions.length + 1];
        targetDimensions[0] = 1;
        System.arraycopy(dimensions, 0, targetDimensions, 1, dimensions.length);
        TensorShape targetShape = TensorShape.of(targetDimensions);

        int[] sourceStrides = source.strides();
        int[] viewStrides = new int[sourceStrides.length + 1];
        viewStrides[0] = source.dims() == 0 ? 1 : dimensions[0] * sourceStrides[0];
        System.arraycopy(sourceStrides, 0, viewStrides, 1, sourceStrides.length);
        java.util.function.Function<int[], int[]> sourceCoordinates = coordinates ->
                java.util.Arrays.copyOfRange(coordinates, 1, coordinates.length);
        return TensorRef.createView(source, targetShape, viewStrides,
                source.storageElementOffset(new int[source.dims()]),
                sourceCoordinates, Map.of(), source.hasCanonicalQuantizedLayout());
    }

    /** Creates a zero-copy view that swaps two dimensions without moving the tensor payload. */
    public TensorRef view(TransposeView operation) {
        Objects.requireNonNull(operation, "operation");
        TensorRef source = Objects.requireNonNull(operation.source(), "source");
        Preconditions.checkArgument(!source.shape().isSparse(), "Transpose views do not support sparse tensors");
        int first = operation.firstDimension();
        int second = operation.secondDimension();
        Preconditions.checkArgument(first >= 0 && first < source.dims()
                        && second >= 0 && second < source.dims(),
                "Transpose dimensions are out of bounds");
        int[] dimensions = source.shape().shapeArray();
        int value = dimensions[first];
        dimensions[first] = dimensions[second];
        dimensions[second] = value;
        TensorShape targetShape = TensorShape.of(dimensions);

        int[] viewStrides = source.strides();
        value = viewStrides[first];
        viewStrides[first] = viewStrides[second];
        viewStrides[second] = value;

        Map<String, TensorRef> sidecars = Map.of();
        boolean canonicalQuantizedLayout = source.hasCanonicalQuantizedLayout();
        if (source.dType() == DType.Q4 || source.dType() == DType.I8) {
            TensorRef sourceScale = quantizedScale(source);
            boolean movesQuantizationAxis = first != second
                    && (first == source.dims() - 1 || second == source.dims() - 1);
            canonicalQuantizedLayout &= sourceScale != null && !movesQuantizationAxis;
            if (canonicalQuantizedLayout) {
                TensorRef scaleView = view(new TransposeView().source(sourceScale).dimensions(first, second));
                sidecars = Map.of(quantizedScaleName(source.dType()), scaleView);
            }
        }
        int firstAxis = first;
        int secondAxis = second;
        java.util.function.Function<int[], int[]> sourceCoordinates = coordinates -> {
            int[] mapped = java.util.Arrays.copyOf(coordinates, coordinates.length);
            int coordinate = mapped[firstAxis];
            mapped[firstAxis] = mapped[secondAxis];
            mapped[secondAxis] = coordinate;
            return mapped;
        };
        int[] origin = sourceCoordinates.apply(new int[targetShape.dims()]);
        return TensorRef.createView(source, targetShape, viewStrides, source.storageElementOffset(origin),
                sourceCoordinates, sidecars, canonicalQuantizedLayout);
    }

    private static TensorRef quantizedScale(TensorRef tensor) {
        return tensor.dType() == DType.Q4
                ? Q4Layout.scale(tensor) : tensor.dType() == DType.I8 ? Q8Layout.scale(tensor) : null;
    }

    private static String quantizedScaleName(DType dType) {
        return dType == DType.Q4 ? Q4Layout.SCALE_SIDECAR : Q8Layout.SCALE_SIDECAR;
    }

    private static TensorShape quantizedScaleShape(DType dType, TensorShape shape) {
        try {
            return dType == DType.Q4 ? Q4Layout.scaleShape(shape) : Q8Layout.scaleShape(shape);
        } catch (IllegalArgumentException unsupportedLayout) {
            return null;
        }
    }

    /** Materializes a rank-2 column concatenation into the caller-owned result. */
    public void cat(Cat operation) {
        Objects.requireNonNull(operation, "operation");
        TensorRef result = Objects.requireNonNull(operation.result(), "result");
        List<TensorRef> inputs = Objects.requireNonNull(operation.inputs(), "inputs");
        Preconditions.checkArgument(operation.dimension() == 1, "Cat currently supports dimension 1 only");
        Preconditions.checkArgument(!inputs.isEmpty(), "Cat requires at least one input");
        int rows = inputs.get(0).shape().first();
        int columns = 0;
        DType dtype = inputs.get(0).dType();
        for (TensorRef input : inputs) {
            Preconditions.checkArgument(input.dims() == 2, "Cat currently supports rank-2 tensors only");
            Preconditions.checkArgument(input.shape().first() == rows, "Cat input row counts must match");
            Preconditions.checkArgument(input.dType() == dtype, "Cat input dtypes must match");
            Preconditions.checkArgument(input.device().equals(result.device()),
                    "Cat tensors must be on the same device");
            columns += input.shape().last();
        }
        Preconditions.checkArgument(result.dims() == 2
                        && result.shape().first() == rows && result.shape().last() == columns,
                "Cat result shape does not match inputs");
        int destinationColumn = 0;
        for (TensorRef input : inputs) {
            int inputColumns = input.shape().last();
            for (int row = 0; row < rows; row++) {
                copy(input, row * inputColumns, result, row * columns + destinationColumn, inputColumns);
            }
            destinationColumn += inputColumns;
        }
    }

    public void removeTensorOperations(TensorProviderKind kind) {
        tensorOperations.remove(java.util.Objects.requireNonNull(kind, "kind"));
        compositeOperations.remove(kind);
    }

    /** Controls whether allocateDirty may return pooled storage without zeroing it. */
    public void allowDirtyTensors(boolean allowDirtyTensors) {
        allocator.allowDirtyTensors(allowDirtyTensors);
    }

    public void setProviderObserver(Consumer<ProviderEvent> providerObserver) {
        this.providerObserver = java.util.Objects.requireNonNull(providerObserver, "providerObserver");
    }

    /** Registers a device allocator used by subsequent device-specific allocations. */
    public void registerDeviceAllocator(DeviceAllocator allocator) {
        this.allocator.registerDeviceAllocator(allocator);
    }

    public Map<TensorProviderKind, TensorOps> tensorOperations() {
        return Map.copyOf(tensorOperations);
    }

    public Map<TensorProviderKind, CompositeOpsProvider> compositeOperationProviders() {
        return Map.copyOf(compositeOperations);
    }

    /** Providers in the same priority order used by the composite fallback dispatch. */
    public java.util.List<TensorOps> orderedTensorOperations() {
        java.util.ArrayList<TensorOps> result = new java.util.ArrayList<>();
        for (TensorProviderKind kind : TensorProviderKind.values()) {
            TensorOps ops = tensorOperations.get(kind);
            if (ops != null) result.add(ops);
        }
        return result;
    }

    public ProviderSelection providersFor(TensorProviderKind... kinds) {
        LinkedHashMap<TensorProviderKind, TensorOps> selected = new LinkedHashMap<>();
        for (TensorProviderKind kind : kinds) {
            TensorOps ops = tensorOperations.get(java.util.Objects.requireNonNull(kind, "kind"));
            if (ops != null) {
                selected.put(kind, ops);
            }
        }
        return new ProviderSelection(this, selected);
    }

    public ProviderChoice providerFor(TensorProviderKind kind) {
        if (!tensorOperations.containsKey(java.util.Objects.requireNonNull(kind, "kind"))) {
            throw new IllegalStateException("No tensor operations registered for " + kind);
        }
        return new ProviderChoice(this, kind);
    }

    public TensorRef allocate(DType dType, TensorShape shape) {
        return allocator.allocate(dType, shape, "cpu");
    }

    public TensorRef allocate(DType dType, TensorShape shape, String device) {
        return allocator.allocate(dType, shape, device);
    }

    public TensorRef allocateDirty(DType dType, TensorShape shape) {
        return allocator.allocateDirty(dType, shape);
    }

    /** Executes a provider-backed batched Conv1D operation. */
    public TensorRef conv1d(Conv1D operation) {
        operation.validate();
        TensorRef originalInput = operation.input();
        TensorRef input = originalInput;
        if (!originalInput.isContiguous()) {
            input = contiguous(originalInput);
            operation.input(input);
            metricRegistry.counter(new MetricName("tensor2.conv1d.input_materializations", Map.of())).inc();
        }
        try {
            TensorRef output = operation.output();
            if (output == null) {
                output = allocate(operation.input().dType(), operation.outputShape(), operation.input().device());
                operation.output(output);
            }
            for (Map.Entry<TensorProviderKind, TensorOps> entry : tensorOperations.entrySet()) {
                Map<String, String> tags = Map.of(TENSOR_OP_KEY, entry.getKey().name());
                Timer timer = metricRegistry.timer(new MetricName("tensor2.conv1d.time", tags));
                long startNanos = System.nanoTime();
                Either<OpSupport, Void> outcome = entry.getValue().conv1d(operation);
                if (outcome.isRight()) {
                    timer.update(System.nanoTime() - startNanos, TimeUnit.NANOSECONDS);
                    metricRegistry.meter(new MetricName("tensor2.conv1d", tags)).mark();
                    observe("conv1d", entry.getKey(), true, output.dType(), operation.input().dType(),
                            operation.weight().dType(), tags);
                    return output;
                }
                metricRegistry.meter(new MetricName("tensor2.conv1d.unsupported", tags)).mark();
                observe("conv1d", entry.getKey(), false, output.dType(), operation.input().dType(),
                        operation.weight().dType(), tags);
            }
            throw new IllegalStateException("No tensor operations support Conv1D");
        } finally {
            operation.input(originalInput);
            if (input != originalInput) {
                input.close();
            }
        }
    }

    /** Copies a logical tensor into row-major storage for providers requiring contiguous input. */
    /** Returns a row-major tensor containing the logical values of {@code source}. */
    public TensorRef contiguous(TensorRef source) {
        Preconditions.checkArgument(source != null, "Source tensor must be set");
        TensorRef result = allocate(source.dType(), source.shape(), source.device());
        int[] coordinates = new int[source.dims()];
        try {
            do {
                result.set(source.get(coordinates), coordinates);
            } while (advance(coordinates, source.shape()));
            return result;
        } catch (RuntimeException | Error failure) {
            result.close();
            throw failure;
        }
    }

    /** Clears tensor payload and quantization sidecar storage. */
    public void clear(TensorRef target) {
        Preconditions.checkArgument(target != null, "Target tensor must be set");
        allocator.clear(target);
    }

    /** Materializes a dense tensor with its dimensions and coordinates reversed. */
    public void transpose(Transpose transpose) {
        TensorRef source = transpose.getSource();
        TensorRef destination = transpose.getDestination();
        Preconditions.checkArgument(source != null, "Source tensor must be set");
        Preconditions.checkArgument(destination != null, "Destination tensor must be set");
        Preconditions.checkArgument(source.dType() == destination.dType(), "Tensor dtypes must match");
        Preconditions.checkArgument(!source.shape().isSparse() && !destination.shape().isSparse(),
                "Cannot transpose sparse tensors");
        Preconditions.checkArgument(source.dims() == destination.dims(), "Tensor ranks must match");
        for (int dimension = 0; dimension < source.dims(); dimension++) {
            Preconditions.checkArgument(destination.shape().dim(dimension)
                            == source.shape().dim(source.dims() - dimension - 1),
                    "Destination shape must reverse source shape");
        }
        int[] cursor = new int[source.dims()];
        do {
            int[] destinationCursor = new int[cursor.length];
            for (int dimension = 0; dimension < cursor.length; dimension++) {
                destinationCursor[dimension] = cursor[cursor.length - dimension - 1];
            }
            destination.set(source.get(cursor), destinationCursor);
        } while (advance(cursor, source.shape()));
    }

    /** Materializes equal-sized logical chunks into caller-owned destination tensors. */
    public void split(Split split) {
        TensorRef source = split.getSource();
        TensorRef[] destinations = split.getDestinations();
        int chunks = split.getChunks();
        int dimension = split.getDimension();
        Preconditions.checkArgument(source != null, "Source tensor must be set");
        Preconditions.checkArgument(destinations != null, "Destination tensors must be set");
        Preconditions.checkArgument(!source.shape().isSparse(), "Cannot split sparse tensors");
        Preconditions.checkArgument(chunks > 0 && destinations.length == chunks,
                "Destination count must equal chunk count");
        Preconditions.checkArgument(dimension >= 0 && dimension < source.dims(), "Split dimension out of bounds");
        int dimensionSize = source.shape().dim(dimension);
        Preconditions.checkArgument(dimensionSize % chunks == 0, "Chunks must be of equal size");
        int[] expectedShape = source.shape().shapeArray();
        expectedShape[dimension] = dimensionSize / chunks;
        for (TensorRef destination : destinations) {
            Preconditions.checkArgument(destination != null, "Destination tensor must be set");
            Preconditions.checkArgument(destination.dType() == source.dType(), "Tensor dtypes must match");
            Preconditions.checkArgument(!destination.shape().isSparse(), "Cannot split into sparse tensors");
            Preconditions.checkArgument(java.util.Arrays.equals(destination.shape().shapeArray(), expectedShape),
                    "Destination shape does not match split shape");
        }

        for (int chunk = 0; chunk < chunks; chunk++) {
            int[] localCursor = new int[source.dims()];
            do {
                int[] sourceCursor = localCursor.clone();
                sourceCursor[dimension] += chunk * expectedShape[dimension];
                destinations[chunk].set(source.get(sourceCursor), localCursor);
            } while (advance(localCursor, TensorShape.of(expectedShape)));
        }
    }

    private boolean advance(int[] cursor, TensorShape shape) {
        for (int dimension = cursor.length - 1; dimension >= 0; dimension--) {
            if (++cursor[dimension] < shape.dim(dimension)) {
                return true;
            }
            cursor[dimension] = 0;
        }
        return false;
    }

    /** Copies a mapped raw tensor payload into tensor2-owned storage. */
    public void copyFrom(ByteBuffer source, TensorRef target) {
        Preconditions.checkArgument(source != null, "Source buffer must be set");
        Preconditions.checkArgument(target != null, "Target tensor must be set");
        long bytes = target.underlying().getMemorySegment().byteSize();
        Preconditions.checkArgument(source.remaining() == bytes,
                "Source bytes %s do not match target storage bytes %s", source.remaining(), bytes);
        MemorySegment sourceSegment = MemorySegment.ofBuffer(source.slice());
        target.underlying().getMemorySegment().copyFrom(sourceSegment);
    }

    /** Copies tensor2 storage, including quantization sidecars, between matching tensors. */
    public void copyStorage(TensorRef source, TensorRef target) {
        Preconditions.checkArgument(source != null && target != null, "Source and target tensors must be set");
        Preconditions.checkArgument(source.dType() == target.dType(), "Tensor dtypes must match");
        Preconditions.checkArgument(source.shape().equals(target.shape()), "Tensor shapes must match");
        if (source.isView() || target.isView() || !source.isContiguous() || !target.isContiguous()) {
            copy(source, 0, target, 0, Math.toIntExact(source.shape().size()));
            return;
        }
        target.underlying().getMemorySegment().copyFrom(source.underlying().getMemorySegment());
        if (source.dType() == DType.I8) {
            copyStorage(Q8Layout.scale(source), Q8Layout.scale(target));
        } else if (source.dType() == DType.Q4) {
            copyStorage(Q4Layout.scale(source), Q4Layout.scale(target));
        }
    }

    /** Copies logical elements using the same offset/length contract as {@code AbstractTensor.copyFrom}. */
    public void copyFrom(TensorRef source, TensorRef target, int sourceOffset, int targetOffset, int length) {
        Preconditions.checkArgument(source != null && target != null, "Source and target tensors must be set");
        Preconditions.checkArgument(source.dType() == target.dType(), "Tensor dtypes must match");
        Preconditions.checkArgument(sourceOffset >= 0 && targetOffset >= 0 && length >= 0,
                "Copy offsets and length must be non-negative");
        Preconditions.checkArgument((long) sourceOffset + length <= source.shape().size(),
                "Source copy range out of bounds");
        Preconditions.checkArgument((long) targetOffset + length <= target.shape().size(),
                "Target copy range out of bounds");
        if (!source.isContiguous() || !target.isContiguous()) {
            Preconditions.checkArgument(source.dType() != DType.Q4 || source.hasCanonicalQuantizedLayout()
                            && target.hasCanonicalQuantizedLayout(),
                    "Q4 partial copies require canonical block/scale layouts");
            copy(source, sourceOffset, target, targetOffset, length);
            return;
        }
        long bytes = source.dType() == DType.Q4
                ? length / 2L
                : (long) length * source.dType().size();
        target.memorySegment().asSlice(target.memorySegmentOffset(targetOffset), bytes)
                .copyFrom(source.memorySegment().asSlice(source.memorySegmentOffset(sourceOffset), bytes));
        if (source.dType() == DType.I8) {
            copyScaleRange(Q8Layout.scale(source), Q8Layout.scale(target), sourceOffset, targetOffset,
                    length, Q8Layout.BLOCK_SIZE);
        } else if (source.dType() == DType.Q4) {
            copyScaleRange(Q4Layout.scale(source), Q4Layout.scale(target), sourceOffset, targetOffset,
                    length, Q4Layout.BLOCK_SIZE);
        }
    }

    private void copyScaleRange(TensorRef source, TensorRef target, int sourceOffset, int targetOffset,
            int length, int blockSize) {
        Preconditions.checkArgument(source != null && target != null, "Quantized scale sidecars are required");
        int sourceScaleOffset = sourceOffset / blockSize;
        int targetScaleOffset = targetOffset / blockSize;
        int scaleLength = length / blockSize;
        long bytes = (long) scaleLength * DType.F32.size();
        target.memorySegment().asSlice(target.memorySegmentOffset(targetScaleOffset), bytes)
                .copyFrom(source.memorySegment().asSlice(source.memorySegmentOffset(sourceScaleOffset), bytes));
    }

    /** Copies a raw F32 scale tensor into a quantized tensor's scale sidecar. */
    public void copyScale(TensorRef sourceScale, TensorRef quantizedTarget) {
        Preconditions.checkArgument(quantizedTarget.dType() == DType.I8 || quantizedTarget.dType() == DType.Q4,
                "Target must be quantized");
        TensorRef targetScale = quantizedTarget.dType() == DType.I8
                ? Q8Layout.scale(quantizedTarget)
                : Q4Layout.scale(quantizedTarget);
        copyStorage(sourceScale, targetScale);
    }

    public boolean shouldQuantizeForEfficiency(TensorRef current, DType desired) {
        Preconditions.checkArgument(current != null, "Current tensor must be set");
        Preconditions.checkArgument(desired != null, "Desired dtype must be set");
        Long currentBytes = allocatedBytes(current.dType(), current.shape());
        Long desiredBytes = allocatedBytes(desired, current.shape());
        return currentBytes != null && desiredBytes != null && desiredBytes < currentBytes;
    }

    /**
     * Converts {@code input} into a newly allocated tensor of {@code outputDType}.
     *
     * <p>This is a convenience method, not an in-place conversion. Hot paths should generally
     * allocate their final destination and use {@link #to(TensorRef, TensorRef)} to avoid an
     * intermediate tensor and a subsequent copy.</p>
     */
    public TensorRef to(TensorRef input, DType outputDType) {
        return to(input, outputDType, Threading.NONE);
    }

    public TensorRef to(TensorRef input, DType outputDType, Threading threading) {
        Preconditions.checkArgument(input != null, "Input tensor must be set");
        Preconditions.checkArgument(outputDType != null, "Output dtype must be set");
        TensorRef output = allocate(outputDType, input.shape(), input.device());
        try {
            to(input, output, threading);
            return output;
        } catch (RuntimeException e) {
            output.close();
            throw e;
        }
    }

    /**
     * Converts {@code input} directly into the caller-owned {@code output} tensor.
     *
     * <p>Prefer this overload when the destination is already known, especially in model
     * execution loops. It avoids the intermediate allocation performed by
     * {@link #to(TensorRef, DType)}.</p>
     */
    public void to(TensorRef input, TensorRef output) {
        to(input, output, Threading.NONE);
    }

    public void to(TensorRef input, TensorRef output, Threading threading) {
        Preconditions.checkArgument(input != null, "Input tensor must be set");
        Preconditions.checkArgument(output != null, "Output tensor must be set");
        Preconditions.checkArgument(input.shape().equals(output.shape()), "Input and output shapes must match");
        Preconditions.checkArgument(input.device().equals(output.device()), "Input and output devices must match");
        for (Map.Entry<TensorProviderKind, TensorOps> entry : tensorOperations.entrySet()) {
            Map<String, String> metricTags = new HashMap<>();
            metricTags.put(TENSOR_OP_KEY, entry.getKey().name());
            metricTags.put("input_type", input.dType().name());
            metricTags.put("output_type", output.dType().name());

            Timer timer = metricRegistry.timer(new MetricName("tensor2.to.time", metricTags));
            long startNanos = System.nanoTime();
            Either<OpSupport, Void> result = entry.getValue().reshape(input, output, threading);
            if (result.isRight()) {
                metricRegistry.meter(new MetricName("tensor2.to", metricTags)).mark();
                timer.update(System.nanoTime() - startNanos, TimeUnit.NANOSECONDS);
                observe("to", entry.getKey(), true, output.dType(), input.dType(), null, Map.of());
                return;
            }
            metricRegistry.meter(new MetricName("tensor2.to.unsupported", metricTags)).mark();
            observe("to", entry.getKey(), false, output.dType(), input.dType(), null, Map.of());
        }
        throw new IllegalStateException("No tensor operations support to from " + input.dType() + " to "
                + output.dType());
    }

    public void copy(TensorRef source, int sourceOffset, TensorRef destination, int destinationOffset, int length) {
        Preconditions.checkArgument(source != null, "Source tensor must be set");
        Preconditions.checkArgument(destination != null, "Destination tensor must be set");
        Preconditions.checkArgument(source.dType() == destination.dType(), "Source and destination dtype must match");
        Preconditions.checkArgument(sourceOffset >= 0 && destinationOffset >= 0 && length >= 0,
                "Copy offsets and length must be non-negative");
        Preconditions.checkArgument(sourceOffset + length <= source.shape().size(), "Source copy range out of bounds");
        Preconditions.checkArgument(destinationOffset + length <= destination.shape().size(),
                "Destination copy range out of bounds");
        if (source.dType() == DType.I8 || source.dType() == DType.Q4) {
            Preconditions.checkArgument(source.hasCanonicalQuantizedLayout()
                            && destination.hasCanonicalQuantizedLayout(),
                    "Raw quantized copies require canonical block/scale layouts");
        }
        if (source.shape().isSparse() || destination.shape().isSparse()
                || source.isContiguous() && destination.isContiguous()) {
            copyContiguousRange(source, sourceOffset, destination, destinationOffset, length);
            return;
        }
        copyStridedRange(source, sourceOffset, destination, destinationOffset, length);
    }

    private void copyContiguousRange(TensorRef source, int sourceOffset, TensorRef destination,
            int destinationOffset, int length) {
        long bytes = source.dType() == DType.Q4 ? length / 2L : (long) length * source.dType().size();
        if (source.dType() == DType.Q4) {
            Preconditions.checkArgument(sourceOffset % 2 == 0 && destinationOffset % 2 == 0 && length % 2 == 0,
                    "Q4 copy ranges must be byte-aligned");
        }
        destination.memorySegment().asSlice(destination.memorySegmentOffset(destinationOffset), bytes)
                .copyFrom(source.memorySegment().asSlice(source.memorySegmentOffset(sourceOffset), bytes));
        if (source.dType() == DType.I8) {
            copyScaleRange(Q8Layout.scale(source), Q8Layout.scale(destination), sourceOffset, destinationOffset,
                    length, Q8Layout.BLOCK_SIZE);
        } else if (source.dType() == DType.Q4) {
            copyScaleRange(Q4Layout.scale(source), Q4Layout.scale(destination), sourceOffset, destinationOffset,
                    length, Q4Layout.BLOCK_SIZE);
        }
    }

    /** Copies a logical range as contiguous final-dimension runs through row-strided views. */
    private void copyStridedRange(TensorRef source, int sourceOffset, TensorRef destination,
            int destinationOffset, int length) {
        Preconditions.checkArgument(!source.shape().isSparse() && !destination.shape().isSparse(),
                "Copying strided sparse tensors is unsupported");
        Preconditions.checkArgument(source.isLastDimensionContiguous() && destination.isLastDimensionContiguous(),
                "Strided copies require unit stride in the final dimension");
        if (source.dType() == DType.I8 || source.dType() == DType.Q4) {
            Preconditions.checkArgument(source.hasCanonicalQuantizedLayout()
                            && destination.hasCanonicalQuantizedLayout(),
                    "Raw quantized copies require canonical block/scale layouts");
        }

        int remaining = length;
        int sourcePosition = sourceOffset;
        int destinationPosition = destinationOffset;
        while (remaining > 0) {
            int[] sourceCoordinates = TensorLayouts.coordinates(source.shape(), sourcePosition);
            int[] destinationCoordinates = TensorLayouts.coordinates(destination.shape(), destinationPosition);
            int sourceLastDimension = sourceCoordinates.length - 1;
            int destinationLastDimension = destinationCoordinates.length - 1;
            int sourceRun = source.shape().dim(sourceLastDimension) - sourceCoordinates[sourceLastDimension];
            int destinationRun = destination.shape().dim(destinationLastDimension)
                    - destinationCoordinates[destinationLastDimension];
            int runLength = Math.min(remaining, Math.min(sourceRun, destinationRun));

            if (source.dType() == DType.I8 || source.dType() == DType.Q4) {
                int blockSize = source.dType() == DType.Q4 ? Q4Layout.BLOCK_SIZE : Q8Layout.BLOCK_SIZE;
                Preconditions.checkArgument(sourceCoordinates[sourceLastDimension] % blockSize == 0
                                && destinationCoordinates[destinationLastDimension] % blockSize == 0
                                && runLength % blockSize == 0,
                        "Quantized strided copies must preserve complete quantization blocks");
            }

            int sourceElementOffset = source.shape().getOffset(sourceCoordinates);
            int destinationElementOffset = destination.shape().getOffset(destinationCoordinates);
            long bytes = source.dType() == DType.Q4
                    ? runLength / 2L : (long) runLength * source.dType().size();
            destination.memorySegment().asSlice(destination.memorySegmentOffset(destinationElementOffset), bytes)
                    .copyFrom(source.memorySegment().asSlice(source.memorySegmentOffset(sourceElementOffset), bytes));
            copyQuantizedRunSidecar(source, sourceCoordinates, destination, destinationCoordinates, runLength);

            sourcePosition += runLength;
            destinationPosition += runLength;
            remaining -= runLength;
        }
    }

    private void copyQuantizedRunSidecar(TensorRef source, int[] sourceCoordinates, TensorRef destination,
            int[] destinationCoordinates, int runLength) {
        if (source.dType() != DType.I8 && source.dType() != DType.Q4) {
            return;
        }
        int blockSize = source.dType() == DType.Q4 ? Q4Layout.BLOCK_SIZE : Q8Layout.BLOCK_SIZE;
        TensorRef sourceScale = quantizedScale(source);
        TensorRef destinationScale = quantizedScale(destination);
        Preconditions.checkArgument(sourceScale != null && destinationScale != null,
                "Quantized scale sidecars are required");
        int[] sourceScaleCoordinates = java.util.Arrays.copyOf(sourceCoordinates, sourceCoordinates.length);
        int[] destinationScaleCoordinates = java.util.Arrays.copyOf(destinationCoordinates,
                destinationCoordinates.length);
        sourceScaleCoordinates[sourceScaleCoordinates.length - 1] /= blockSize;
        destinationScaleCoordinates[destinationScaleCoordinates.length - 1] /= blockSize;
        long scaleBytes = (long) (runLength / blockSize) * DType.F32.size();
        destinationScale.memorySegment().asSlice(destinationScale.memorySegmentOffset(
                        destinationScale.shape().getOffset(destinationScaleCoordinates)), scaleBytes)
                .copyFrom(sourceScale.memorySegment().asSlice(sourceScale.memorySegmentOffset(
                        sourceScale.shape().getOffset(sourceScaleCoordinates)), scaleBytes));
    }

    /**
     * Gathers vocabulary rows into a dense output and applies a scalar scale.
     *
     * <p>This is the TensorRef provider boundary for scaled token embeddings.
     * The current implementation composes row copy and provider scale; a
     * fused provider kernel can replace it without changing model code.</p>
     *
     * @param output writable output shaped {@code [inputIds.length, hidden]}
     * @param embeddings vocabulary table shaped {@code [vocabulary, hidden]}
     * @param inputIds token IDs to gather
     * @param scale scale applied to each gathered row
     */
    public void gatherRowsScale(TensorRef output, TensorRef embeddings, int[] inputIds, float scale) {
        Preconditions.checkArgument(output.dims() == 2 && embeddings.dims() == 2,
                "gatherRowsScale expects 2D tensors");
        Preconditions.checkArgument(output.shape().first() == inputIds.length,
                "inputIds length must match output rows");
        Preconditions.checkArgument(output.shape().last() == embeddings.shape().last(),
                "embedding hidden size mismatch");
        Preconditions.checkArgument(Float.isFinite(scale), "scale must be finite");
        Preconditions.checkArgument(output.shape().last() == embeddings.shape().last(),
                "embedding hidden size mismatch");
        Preconditions.checkArgument(Float.isFinite(scale), "scale must be finite");
        for (Map.Entry<TensorProviderKind, TensorOps> entry : tensorOperations.entrySet()) {
            Either<OpSupport, Void> result = entry.getValue().gatherRowsScale(output, embeddings, inputIds, scale);
            if (result.isRight()) {
                observe("gather_rows_scale", entry.getKey(), true, output.dType(), embeddings.dType(), null, Map.of());
                return;
            }
            observe("gather_rows_scale", entry.getKey(), false, output.dType(), embeddings.dType(), null, Map.of());
        }
        throw new IllegalStateException("No tensor operations support gatherRowsScale");
    }

    /** Multiplies every element of a contiguous 2D TensorRef by one scalar. */
    public void multiplyAll(float factor, TensorRef target) {
        Preconditions.checkArgument(target != null, "Target tensor must be set");
        Preconditions.checkArgument(target.dims() == 2, "multiplyAll expects a 2D tensor");
        Preconditions.checkArgument(Float.isFinite(factor), "scale must be finite");
        for (Map.Entry<TensorProviderKind, TensorOps> entry : tensorOperations.entrySet()) {
            Either<OpSupport, Void> result = entry.getValue().multiplyAll(factor, target);
            if (result.isRight()) {
                observe("multiply_all", entry.getKey(), true, target.dType(), target.dType(), null, Map.of());
                return;
            }
            observe("multiply_all", entry.getKey(), false, target.dType(), target.dType(), null, Map.of());
        }
        throw new IllegalStateException("No tensor operations support multiplyAll");
    }

    private void copyQuantizedScale(TensorRef sourceScale, TensorRef destinationScale, int blockSize,
            int sourceOffset, int destinationOffset, int length) {
        if (sourceScale == null || destinationScale == null) {
            return;
        }
        Preconditions.checkArgument(sourceOffset % blockSize == 0 && destinationOffset % blockSize == 0
                && length % blockSize == 0, "Quantized scale copy ranges must be block-aligned");
        int sourceScaleOffset = sourceOffset / blockSize;
        int destinationScaleOffset = destinationOffset / blockSize;
        int scaleLength = length / blockSize;
        destinationScale.memorySegment().asSlice(destinationScale.memorySegmentOffset(destinationScaleOffset),
                (long) scaleLength * DType.F32.size())
                .copyFrom(sourceScale.memorySegment().asSlice(sourceScale.memorySegmentOffset(sourceScaleOffset),
                        (long) scaleLength * DType.F32.size()));
    }

    private Long allocatedBytes(DType dType, TensorShape shape) {
        long values = shape.size();
        return switch (dType) {
            case F32, F16, BF16 -> values * dType.size();
            case I8 -> shape.last() % Q8Layout.BLOCK_SIZE == 0
                    && shape.sparseColumnOffset() % Q8Layout.BLOCK_SIZE == 0
                    && shape.sparseColumnLength() % Q8Layout.BLOCK_SIZE == 0
                    ? values + Q8Layout.scaleShape(shape).size() * DType.F32.size()
                    : null;
            case Q4 -> shape.last() % Q4Layout.BLOCK_SIZE == 0
                    && shape.sparseColumnOffset() % Q4Layout.BLOCK_SIZE == 0
                    && shape.sparseColumnLength() % Q4Layout.BLOCK_SIZE == 0
                    ? values / 2 + Q4Layout.scaleShape(shape).size() * DType.F32.size()
                    : null;
            default -> null;
        };
    }

    public void multiplyAccumulate(MultiplyAccumulate multiplyAccumulate){
        multiplyAccumulate(multiplyAccumulate, Map.of());
    }

    public void accumulate(Accumulate accumulate) {
        accumulate(accumulate, Map.of());
    }

    public void argMax(ArgMax argMax) {
        TensorRef input = argMax.getInput();
        TensorRef output = argMax.getOutput();
        Preconditions.checkArgument(input != null, "Input tensor must be set");
        Preconditions.checkArgument(output != null, "Output tensor must be set");
        for (Map.Entry<TensorProviderKind, TensorOps> entry : tensorOperations.entrySet()) {
            Either<OpSupport, Void> result = entry.getValue().argMax(input, output,
                    argMax.getOffset(), argMax.getLength());
            if (result.isRight()) {
                return;
            }
        }
        throw new IllegalStateException("No tensor operations support argMax");
    }

    public void max(Max max) {
        TensorRef input = max.getSource();
        TensorRef output = max.getDestination();
        Preconditions.checkArgument(input != null, "Source tensor must be set");
        Preconditions.checkArgument(output != null, "Destination tensor must be set");
        for (Map.Entry<TensorProviderKind, TensorOps> entry : tensorOperations.entrySet()) {
            Either<OpSupport, Void> result = entry.getValue().max(input, max.getRow(), max.getOffset(),
                    max.getLength(), output);
            if (result.isRight()) {
                return;
            }
        }
        throw new IllegalStateException("No tensor operations support max");
    }

    /** Executes {@code input.max(dim, keepdim)} and returns values and argmax indices. */
    public MaxReductionResult max(MaxReduction operation) {
        java.util.Objects.requireNonNull(operation, "operation");
        operation.validateSource();
        TensorRef source = operation.source();
        TensorShape shape = TensorShape.of(operation.outputShape());
        TensorRef values = allocate(source.dType(), shape, source.device());
        TensorRef indices = null;
        try {
            // Tensor2 does not yet store I64; the index values are exact for Spark's bounded sequence lengths.
            indices = allocate(DType.F32, shape, source.device());
            operation.outputs(values, indices);
            operation.validate();
            for (TensorOps ops : tensorOperations.values()) {
                if (ops.maxReduction(operation).isRight()) {
                    return new MaxReductionResult(values, indices);
                }
            }
            throw new IllegalStateException("No tensor operations support max reduction");
        } catch (RuntimeException | Error error) {
            values.close();
            if (indices != null) indices.close();
            throw error;
        }
    }

    public MaxReductionResult max(TensorRef input, int dimension, boolean keepDim) {
        return max(new MaxReduction(input).dim(dimension).keepDim(keepDim));
    }

    /** Returns a new tensor for broadcast subtraction; neither operand is modified. */
    public TensorRef subtract(Subtract operation) {
        java.util.Objects.requireNonNull(operation, "operation");
        operation.validateInputs();
        TensorRef left = operation.left();
        TensorRef output = allocate(left.dType(), left.shape(), left.device());
        try {
            operation.output(output);
            operation.validate();
            for (TensorOps ops : tensorOperations.values()) {
                if (ops.subtract(operation).isRight()) return output;
            }
            throw new IllegalStateException("No tensor operations support broadcast subtraction");
        } catch (RuntimeException | Error error) {
            output.close();
            throw error;
        }
    }

    public TensorRef subtract(TensorRef left, TensorRef right) {
        return subtract(new Subtract(left, right));
    }

    /** Returns a new tensor for broadcast multiplication; neither operand is modified. */
    public TensorRef multiply(Multiply operation) {
        java.util.Objects.requireNonNull(operation, "operation");
        operation.validateInputs();
        TensorRef left = operation.left();
        TensorRef output = allocate(left.dType(), TensorShape.of(operation.outputShape()), left.device());
        try {
            operation.output(output);
            operation.validate();
            for (Map.Entry<TensorProviderKind, TensorOps> entry : tensorOperations.entrySet()) {
                Map<String, String> metricTags = Map.of(TENSOR_OP_KEY, entry.getKey().name());
                Timer timer = metricRegistry.timer(new MetricName("tensor2.multiply.time", metricTags));
                long startNanos = System.nanoTime();
                if (entry.getKey() == TensorProviderKind.PANAMA) {
                    String plan = BroadcastMultiplyTuner.plan(operation);
                    operation.strategy(broadcastMultiplyTuner.choose(plan));
                    try {
                        if (entry.getValue().multiply(operation).isRight()) {
                            long elapsed = System.nanoTime() - startNanos;
                            broadcastMultiplyTuner.observe(plan, operation.strategy(), elapsed);
                            timer.update(elapsed, TimeUnit.NANOSECONDS);
                            Tensor2TimingCsv.record(operation, entry.getKey(), elapsed);
                            return output;
                        }
                    } catch (RuntimeException | Error error) {
                        broadcastMultiplyTuner.observe(plan, operation.strategy(), Long.MAX_VALUE);
                        throw error;
                    }
                    continue;
                }
                if (entry.getValue().multiply(operation).isRight()) {
                    long elapsedNanos = System.nanoTime() - startNanos;
                    timer.update(elapsedNanos, TimeUnit.NANOSECONDS);
                    Tensor2TimingCsv.record(operation, entry.getKey(), elapsedNanos);
                    return output;
                }
            }
            throw new IllegalStateException("No tensor operations support broadcast multiplication");
        } catch (RuntimeException | Error error) {
            output.close();
            throw error;
        }
    }

    public TensorRef multiply(TensorRef left, TensorRef right) {
        return multiply(new Multiply(left, right));
    }

    /** Returns a new tensor for broadcast addition; neither operand is modified. */
    public TensorRef add(Add operation) {
        java.util.Objects.requireNonNull(operation, "operation");
        operation.validateInputs();
        TensorRef left = operation.left();
        TensorRef output = allocate(left.dType(), TensorShape.of(operation.outputShape()), left.device());
        try {
            operation.output(output);
            operation.validate();
            for (Map.Entry<TensorProviderKind, TensorOps> entry : tensorOperations.entrySet()) {
                if (entry.getValue().add(operation).isRight()) return output;
            }
            throw new IllegalStateException("No tensor operations support broadcast addition");
        } catch (RuntimeException | Error error) {
            output.close();
            throw error;
        }
    }

    public TensorRef add(TensorRef left, TensorRef right) {
        return add(new Add(left, right));
    }

    /** Executes {@code softmax(input, dim=-1, dtype=F32)} and returns its F32 result. */
    public TensorRef softmax(Softmax operation) {
        java.util.Objects.requireNonNull(operation, "operation");
        operation.validateSource();
        TensorRef source = operation.source();
        TensorRef output = allocate(DType.F32, source.shape(), source.device());
        try {
            operation.output(output);
            operation.validate();
            for (TensorOps ops : tensorOperations.values()) {
                if (ops.softmax(operation).isRight()) return output;
            }
            throw new IllegalStateException("No tensor operations support softmax");
        } catch (RuntimeException | Error error) {
            output.close();
            throw error;
        }
    }

    public void exp(Exp exp) {
        TensorRef input = exp.getSource();
        TensorRef output = exp.getDestination();
        Preconditions.checkArgument(input != null, "Source tensor must be set");
        Preconditions.checkArgument(output != null, "Destination tensor must be set");
        for (Map.Entry<TensorProviderKind, TensorOps> entry : tensorOperations.entrySet()) {
            Either<OpSupport, Void> result = entry.getValue().exp(input, output, exp.getOffset(), exp.getLength());
            if (result.isRight()) {
                return;
            }
        }
        throw new IllegalStateException("No tensor operations support exp");
    }

    public void neg(Neg neg) {
        TensorRef input = neg.getSource();
        TensorRef output = neg.getDestination();
        Preconditions.checkArgument(input != null, "Source tensor must be set");
        Preconditions.checkArgument(output != null, "Destination tensor must be set");
        for (Map.Entry<TensorProviderKind, TensorOps> entry : tensorOperations.entrySet()) {
            Either<OpSupport, Void> result = entry.getValue().neg(input, output);
            if (result.isRight()) {
                return;
            }
        }
        throw new IllegalStateException("No tensor operations support neg");
    }

    public void sigmoid(Sigmoid sigmoid) {
        for (TensorOps ops : tensorOperations.values()) {
            if (ops.sigmoid(sigmoid.target()).isRight()) return;
        }
        throw new IllegalStateException("No tensor operations support sigmoid");
    }

    /** Applies PyTorch-compatible Softplus while preserving the source shape. */
    public TensorRef softplus(Softplus operation) {
        Objects.requireNonNull(operation, "operation");
        TensorRef source = operation.source();
        TensorRef destination = operation.destination();
        Preconditions.checkArgument(source.dims() >= 2, "Softplus requires a tensor rank of at least two");
        if (destination == null) {
            destination = allocate(source.dType(), source.shape(), source.device());
            operation.destination(destination);
        }
        Preconditions.checkArgument(destination.shape().equals(source.shape()),
                "Softplus source and destination shapes must match");
        for (Map.Entry<TensorProviderKind, TensorOps> entry : tensorOperations.entrySet()) {
            Map<String, String> tags = Map.of(TENSOR_OP_KEY, entry.getKey().name());
            Either<OpSupport, Void> result = entry.getValue().softplus(operation);
            if (result.isRight()) {
                metricRegistry.meter(new MetricName("tensor2.softplus", tags)).mark();
                return destination;
            }
            metricRegistry.meter(new MetricName("tensor2.softplus.unsupported", tags)).mark();
        }
        throw new IllegalStateException("No tensor operations support Softplus");
    }

    public void headwiseMultiply(HeadwiseMultiply operation) {
        for (TensorOps ops : tensorOperations.values()) {
            if (ops.headwiseMultiply(operation).isRight()) return;
        }
        throw new IllegalStateException("No tensor operations support headwise multiply");
    }

    public void sum(Sum sum) {
        TensorRef input = sum.getSource();
        TensorRef output = sum.getDestination();
        Preconditions.checkArgument(input != null, "Source tensor must be set");
        Preconditions.checkArgument(output != null, "Destination tensor must be set");
        for (Map.Entry<TensorProviderKind, TensorOps> entry : tensorOperations.entrySet()) {
            Either<OpSupport, Void> result = entry.getValue().sum(input, sum.getRow(), sum.getOffset(),
                    sum.getLength(), output);
            if (result.isRight()) {
                return;
            }
        }
        throw new IllegalStateException("No tensor operations support sum");
    }

    public void accumulate(Accumulate accumulate, Map<String, String> tags) {
        TensorRef source = accumulate.getSource();
        TensorRef destination = accumulate.getDestination();
        Preconditions.checkArgument(destination != null, "Destination tensor must be set");
        Preconditions.checkArgument(source != null, "Source tensor must be set");
        Preconditions.checkArgument(destination.device().equals(source.device()), "Tensors must be on the same device");
        Preconditions.checkArgument(destination.dims() == source.dims(), "Tensors must have the same rank");
        Preconditions.checkArgument(destination.shape().last() == source.shape().last(),
                "Tensors must have the same last dimension");
        Preconditions.checkArgument(source.shape().first() == 1 || destination.shape().first() == source.shape().first(),
                "Source tensor must be broadcastable over destination rows");
        for (Map.Entry<TensorProviderKind, TensorOps> entry : tensorOperations.entrySet()) {
            Map<String, String> metricTags = new HashMap<>(tags);
            metricTags.put(TENSOR_OP_KEY, entry.getKey().name());
            Timer timer = metricRegistry.timer(new MetricName("tensor2.accumulate.time", metricTags));
            long startNanos = System.nanoTime();
            Either<OpSupport, Void> result = entry.getValue().accumulate(destination, source,
                    accumulate.getOffset(), accumulate.getLength(), accumulate.getThreading());
            if (result.isRight()) {
                metricRegistry.meter(new MetricName("tensor2.accumulate", metricTags)).mark();
                timer.update(System.nanoTime() - startNanos, TimeUnit.NANOSECONDS);
                observe("accumulate", entry.getKey(), true, destination.dType(), destination.dType(),
                        source.dType(), tags);
                return;
            }
            metricRegistry.meter(new MetricName("tensor2.accumulate.unsupported", metricTags)).mark();
            observe("accumulate", entry.getKey(), false, destination.dType(), destination.dType(),
                    source.dType(), tags);
        }
        throw new IllegalStateException("No tensor operations support accumulate");
    }

    public void multiplyAccumulate(MultiplyAccumulate multiplyAccumulate, Map<String, String> tags){
        TensorRef source = multiplyAccumulate.getSource();
        TensorRef destination = multiplyAccumulate.getDestination();
        Preconditions.checkArgument(destination != null, "Destination tensor must be set");
        Preconditions.checkArgument(source != null, "Source tensor must be set");
        Preconditions.checkArgument(destination.device().equals(source.device()), "Tensors must be on the same device");
        Preconditions.checkArgument(destination.dims() == source.dims(), "Tensors must have the same rank");
        Preconditions.checkArgument(destination.shape().last() == source.shape().last(),
                "Tensors must have the same last dimension");
        Preconditions.checkArgument(source.shape().first() == 1 || destination.shape().first() == source.shape().first(),
                "Source tensor must be broadcastable over destination rows");

        for (Map.Entry<TensorProviderKind, TensorOps> entry : tensorOperations.entrySet()) {
            Map<String, String> metricTags = new HashMap<>(tags);
            metricTags.put(TENSOR_OP_KEY, entry.getKey().name());

            Timer timer = metricRegistry.timer(new MetricName("tensor2.multiply_accumulate.time", metricTags));
            long startNanos = System.nanoTime();
            Either<OpSupport, Void> result = entry.getValue().multiplyAccumulate(destination, source,
                    multiplyAccumulate.getOffset(), multiplyAccumulate.getLength());
            if (result.isRight()) {
                metricRegistry.meter(new MetricName("tensor2.multiply_accumulate", metricTags)).mark();
                timer.update(System.nanoTime() - startNanos, TimeUnit.NANOSECONDS);
                observe("multiply_accumulate", entry.getKey(), true, destination.dType(), destination.dType(),
                        source.dType(), tags);
                return;
            }
            metricRegistry.meter(new MetricName("tensor2.multiply_accumulate.unsupported", metricTags)).mark();
            observe("multiply_accumulate", entry.getKey(), false, destination.dType(), destination.dType(),
                    source.dType(), tags);
        }
        throw new IllegalStateException("No tensor operations support multiplyAccumulate");
    }

    public void batchDotProduct(BatchDotProduct operation) {
        batchDotProduct(operation, Map.of());
    }

    public void batchDotProduct(BatchDotProduct operation, Map<String, String> tags) {
        TensorRef result = operation.result();
        TensorRef a = operation.a();
        TensorRef b = operation.b();
        Preconditions.checkArgument(result != null, "Result tensor must be set");
        Preconditions.checkArgument(a != null, "A tensor must be set");
        Preconditions.checkArgument(b != null, "B tensor must be set");
        Preconditions.checkArgument(result.device().equals(a.device()) && result.device().equals(b.device()),
                "Tensors must be on the same device");
        // TODO: Revisit this once the threading API is finalized. Top-level BF16
        // operations benefit from CHUNK + PROVIDER, but operations inside model
        // runChunks callbacks must retain caller-managed threading (CHUNK + NONE).
        // The generic Panama BF16 batch gemmer is row-serial. Prefer the provider
        // chunk kernel for BF16 activations/weights so native providers can use
        // their parallel GEMM implementation.
        if (operation.kernel() == GemmKernel.BATCH
                && (a.dType() == DType.F32 || a.dType() == DType.BF16)
                && b.dType() == DType.BF16 && result.dType() == DType.F32) {
            operation.kernel(GemmKernel.CHUNK).threading(Threading.PROVIDER);
        }
        Preconditions.checkArgument(result.dType() == DType.F32
                        || (result.dType() == DType.BF16 && a.dType() == DType.BF16
                        && b.dType() == DType.BF16),
                "Batch dot output must be F32, or BF16 for BF16 inputs and weights");
        Preconditions.checkArgument(result.dims() == 2 && a.dims() == 2 && b.dims() == 2,
                "Batch dot requires 2D tensors");
        Preconditions.checkArgument(operation.aRowOffset() >= 0
                && operation.aRowOffset() + result.shape().first() <= a.shape().first(),
                "A row window is out of bounds");
        Preconditions.checkArgument(operation.aColumnOffset() >= 0 && operation.bColumnOffset() >= 0
                && operation.columnLength() >= 0
                && operation.aColumnOffset() + operation.columnLength() <= a.shape().last()
                && operation.bColumnOffset() + operation.columnLength() <= b.shape().last(),
                "Column window is out of bounds");
        Preconditions.checkArgument(operation.bRowOffset() >= 0 && operation.rowChunkSize() >= 0
                && operation.bRowOffset() + operation.rowChunkSize() <= b.shape().first(),
                "B row window is out of bounds");
        Preconditions.checkArgument(operation.resultRowOffset() >= 0
                && operation.resultRowOffset() + operation.bRowOffset() + operation.rowChunkSize()
                <= result.shape().last(), "Result row offset is out of bounds");

        if (operation.kernel() == GemmKernel.TILED) {
            Preconditions.checkArgument(operation.threading() == Threading.PROVIDER,
                    "TILED batch dot products require PROVIDER threading");
            if (operation.rowChunkSize() == 0) return;
            if (a.dType() == DType.BF16 && b.dType() == DType.BF16 && result.shape().first() == 1) {
                // Native BF16 ROW already schedules the output rows through its persistent
                // provider pool. Splitting a one-row projection here would create one Lighter
                // task per tile, and each task would then wait on the shared native pool's
                // single active operation. That is nested scheduling, not PyTorch-style
                // matrix tiling, and turns the pathological one-row case into many serialized
                // native submissions. Multi-row BF16 TILED operations retain normal tiling.
                batchDotProduct(operation.withExecution(GemmKernel.ROW, Threading.PROVIDER), tags);
                return;
            }
            GemmKernel tileKernel = GemmKernel.BATCH;
            int tileSize = operation.tileSize();
            int tileCount = (operation.rowChunkSize() + tileSize - 1) / tileSize;
            ForkJoinTask<?>[] tasks = new ForkJoinTask<?>[tileCount];
            for (int tile = 0; tile < tileCount; tile++) {
                int tileStart = operation.bRowOffset() + tile * tileSize;
                int tileRows = Math.min(tileSize, operation.rowChunkSize() - tile * tileSize);
                BatchDotProduct tileOperation = operation.withRowRange(tileStart, tileRows, tileKernel)
                        .threading(Threading.NONE);
                tasks[tile] = providerPool.submit(() -> batchDotProduct(tileOperation, tags));
            }
            for (ForkJoinTask<?> task : tasks) task.join();
            return;
        }

        for (Map.Entry<TensorProviderKind, TensorOps> entry : tensorOperations.entrySet()) {
            Map<String, String> metricTags = new HashMap<>(tags);
            metricTags.put(TENSOR_OP_KEY, entry.getKey().name());

            Timer timer = metricRegistry.timer(new MetricName("tensor2.batch_dot_product.time", metricTags));
            long startNanos = System.nanoTime();
            Either<OpSupport, Void> outcome = entry.getValue().batchDotProduct(operation);
            if (outcome.isLeft() && operation.threading() == Threading.PROVIDER) {
                outcome = entry.getValue().batchDotProduct(
                        operation.withExecution(operation.kernel(), Threading.NONE));
            }
            if (outcome.isLeft() && operation.kernel() == GemmKernel.ROW) {
                outcome = entry.getValue().batchDotProduct(
                        operation.withExecution(GemmKernel.BATCH, Threading.NONE));
            }
            if (outcome.isRight()) {
                metricRegistry.meter(new MetricName("tensor2.batch_dot_product", metricTags)).mark();
                long elapsedNanos = System.nanoTime() - startNanos;
                timer.update(elapsedNanos, TimeUnit.NANOSECONDS);
                Tensor2TimingCsv.record(operation, entry.getKey(), elapsedNanos);
                observe("batch_dot_product", entry.getKey(), true, result.dType(), a.dType(), b.dType(), tags);
                return;
            }
            metricRegistry.meter(new MetricName("tensor2.batch_dot_product.unsupported", metricTags)).mark();
            observe("batch_dot_product", entry.getKey(), false, result.dType(), a.dType(), b.dType(), tags);
        }
        throw new IllegalStateException("No tensor operations support batchDotProduct");
    }

    public void dotProductRows(TensorRef output, TensorRef input, TensorRef weights,
            int inputStart, int inputLength, int weightRowStart, int weightRowCount, int outputColumnStart) {
        dotProductRows(output, input, weights, inputStart, inputStart, inputLength, weightRowStart,
                weightRowCount, outputColumnStart, Map.of());
    }

    public void dotProductRows(TensorRef output, TensorRef input, TensorRef weights,
            int inputColumnStart, int weightColumnStart, int columnLength, int weightRowStart,
            int weightRowCount, int outputColumnStart) {
        dotProductRows(output, input, weights, inputColumnStart, weightColumnStart, columnLength, weightRowStart,
                weightRowCount, outputColumnStart, Map.of());
    }

    public void dotProductRows(TensorRef output, TensorRef input, TensorRef weights,
            int inputColumnStart, int weightColumnStart, int columnLength, int weightRowStart,
            int weightRowCount, int outputColumnStart, Map<String, String> tags) {
        dotProductRows(output, input, weights, inputColumnStart, weightColumnStart, columnLength, weightRowStart,
                weightRowCount, outputColumnStart, GemmKernel.ROW, Threading.PROVIDER, tags);
    }

    public void dotProductRows(TensorRef output, TensorRef input, TensorRef weights,
            int inputColumnStart, int weightColumnStart, int columnLength, int weightRowStart,
            int weightRowCount, int outputColumnStart, GemmKernel kernel, Threading threading) {
        dotProductRows(output, input, weights, inputColumnStart, weightColumnStart, columnLength, weightRowStart,
                weightRowCount, outputColumnStart, kernel, threading, Map.of());
    }

    private void dotProductRows(TensorRef output, TensorRef input, TensorRef weights,
            int inputColumnStart, int weightColumnStart, int columnLength, int weightRowStart,
            int weightRowCount, int outputColumnStart, GemmKernel kernel, Threading threading,
            Map<String, String> tags) {
        Preconditions.checkArgument(output != null, "Output tensor must be set");
        Preconditions.checkArgument(input != null, "Input tensor must be set");
        Preconditions.checkArgument(weights != null, "Weights tensor must be set");
        Preconditions.checkArgument(output.device().equals(input.device())
                        && output.device().equals(weights.device()),
                "Tensors must be on the same device");
        Preconditions.checkArgument(output.dims() == 2 && input.dims() == 2 && weights.dims() == 2,
                "dotProductRows requires 2D tensors");
        Preconditions.checkArgument(output.shape().first() == input.shape().first(),
                "Output and input row counts must match");
        Preconditions.checkArgument(inputColumnStart >= 0 && weightColumnStart >= 0 && columnLength >= 0
                        && inputColumnStart + columnLength <= input.shape().last()
                        && weightColumnStart + columnLength <= weights.shape().last(),
                "Input range is out of bounds");
        Preconditions.checkArgument(weightRowStart >= 0 && weightRowCount >= 0
                        && weightRowStart + weightRowCount <= weights.shape().first(),
                "Weight row range is out of bounds");
        Preconditions.checkArgument(outputColumnStart >= 0
                        && outputColumnStart + weightRowCount <= output.shape().last(),
                "Output column range is out of bounds");

        for (Map.Entry<TensorProviderKind, TensorOps> entry : tensorOperations.entrySet()) {
            Map<String, String> metricTags = new HashMap<>(tags);
            metricTags.put(TENSOR_OP_KEY, entry.getKey().name());
            metricTags.put("output_dtype", output.dType().name());
            metricTags.put("input_dtype", input.dType().name());
            metricTags.put("weight_dtype", weights.dType().name());
            metricTags.put("output_rows", Long.toString(output.shape().first()));
            metricTags.put("output_columns", Long.toString(output.shape().last()));
            metricTags.put("input_rows", Long.toString(input.shape().first()));
            metricTags.put("input_columns", Long.toString(input.shape().last()));
            metricTags.put("weight_rows", Long.toString(weights.shape().first()));
            metricTags.put("weight_columns", Long.toString(weights.shape().last()));
            metricTags.put("input_column_start", Integer.toString(inputColumnStart));
            metricTags.put("weight_column_start", Integer.toString(weightColumnStart));
            metricTags.put("column_length", Integer.toString(columnLength));
            metricTags.put("weight_row_start", Integer.toString(weightRowStart));
            metricTags.put("weight_row_count", Integer.toString(weightRowCount));
            metricTags.put("output_column_start", Integer.toString(outputColumnStart));
            metricTags.put("kernel", kernel.name());
            metricTags.put("threading", threading.name());
            Timer timer = metricRegistry.timer(new MetricName("tensor2.dot_product_rows.time", metricTags));
            long startNanos = System.nanoTime();
            Either<OpSupport, Void> outcome = entry.getValue().dotProductRows(output, input, weights,
                    inputColumnStart, weightColumnStart, columnLength, weightRowStart, weightRowCount,
                    outputColumnStart, kernel, threading);
            if (outcome.isRight()) {
                metricRegistry.meter(new MetricName("tensor2.dot_product_rows", metricTags)).mark();
                long elapsedNanos = System.nanoTime() - startNanos;
                timer.update(elapsedNanos, TimeUnit.NANOSECONDS);
                Tensor2TimingCsv.recordRows(output, input, weights, inputColumnStart, weightColumnStart,
                         columnLength, weightRowStart, weightRowCount, outputColumnStart, entry.getKey(),
                         threading, kernel, elapsedNanos);
                observe("dot_product_rows", entry.getKey(), true, output.dType(), input.dType(), weights.dType(), tags);
                return;
            }
            metricRegistry.meter(new MetricName("tensor2.dot_product_rows.unsupported", metricTags)).mark();
            observe("dot_product_rows", entry.getKey(), false, output.dType(), input.dType(), weights.dType(), tags);
        }
        throw new IllegalStateException("No tensor operations support dotProductRows");
    }

    public void dotProductBatchChunk(DotProductBatchChunk operation) {
        Objects.requireNonNull(operation, "operation");
        TensorRef[] results = operation.results();
        TensorRef[] weights = operation.weights();
        Preconditions.checkArgument(results != null && weights != null && results.length == weights.length
                && results.length > 0, "Paired projection results and weights must have equal non-zero lengths");
        Preconditions.checkArgument(operation.input() != null, "Paired projection input must be set");
        for (int i = 0; i < results.length; i++) {
            Preconditions.checkArgument(results[i] != null && weights[i] != null,
                    "Paired projection tensors must be set");
        }
        for (Map.Entry<TensorProviderKind, TensorOps> entry : tensorOperations.entrySet()) {
            Either<OpSupport, Void> outcome = entry.getValue().dotProductBatchChunk(operation);
            if (outcome.isRight()) {
                observe("dot_product_batch_chunk", entry.getKey(), true, results[0].dType(),
                        operation.input().dType(), weights[0].dType(), Map.of());
                return;
            }
            observe("dot_product_batch_chunk", entry.getKey(), false, results[0].dType(),
                    operation.input().dType(), weights[0].dType(), Map.of());
        }
        throw new UnsupportedOperationException("No tensor operations support dotProductBatchChunk");
    }

    public boolean supportsDotProductBatchChunk(DotProductBatchChunk operation) {
        for (TensorOps ops : tensorOperations.values()) {
            if (ops.supportsDotProductBatchChunk(operation)) {
                return true;
            }
        }
        return false;
    }

    Either<OpSupport, Void> activationMultiplyQuantize(ActivationMultiplyQuantize operation) {
        for (CompositeOpsProvider provider : compositeOperations.values()) {
            Either<OpSupport, Void> outcome = provider.activationMultiplyQuantize(operation);
            if (outcome.isRight()) {
                return outcome;
            }
        }
        return Either.Left(OpSupport.Unsupported);
    }

    Either<OpSupport, Void> gemmAccumulate(GemmAccumulate operation) {
        for (CompositeOpsProvider provider : compositeOperations.values()) {
            if (provider.supportsGemmAccumulate(operation)) {
                Either<OpSupport, Void> outcome = provider.gemmAccumulate(operation);
                if (outcome.isRight()) return outcome;
            }
        }
        return Either.Left(OpSupport.Unsupported);
    }

    boolean supportsActivationMultiplyQuantize(ActivationMultiplyQuantize operation) {
        for (CompositeOpsProvider provider : compositeOperations.values()) {
            if (provider.supportsActivationMultiplyQuantize(operation)) {
                return true;
            }
        }
        return false;
    }


    public void saxpy(float alpha, TensorRef x, TensorRef y, int xOffset, int yOffset, int length) {
        Preconditions.checkArgument(x != null && y != null, "SAXPY tensors must be set");
        Preconditions.checkArgument(x.dims() == 2 && y.dims() == 2 && y.shape().first() == 1,
                "SAXPY requires 2D x and one-row y tensors");
        Preconditions.checkArgument(xOffset >= 0 && yOffset >= 0 && length >= 0
                        && xOffset + length <= x.shape().last()
                        && yOffset + length <= y.shape().last(),
                "SAXPY range is out of bounds");
        for (Map.Entry<TensorProviderKind, TensorOps> entry : tensorOperations.entrySet()) {
            Map<String, String> metricTags = new HashMap<>();
            metricTags.put(TENSOR_OP_KEY, entry.getKey().name());
            metricTags.put("mode", "scalar");
            Timer timer = metricRegistry.timer(new MetricName("tensor2.saxpy.time", metricTags));
            long startNanos = System.nanoTime();
            if (entry.getValue().saxpy(alpha, x, y, xOffset, yOffset, length).isRight()) {
                metricRegistry.meter(new MetricName("tensor2.saxpy", metricTags)).mark();
                timer.update(System.nanoTime() - startNanos, TimeUnit.NANOSECONDS);
                observe("saxpy", entry.getKey(), true, y.dType(), x.dType(), null, Map.of("mode", "scalar"));
                return;
            }
            metricRegistry.meter(new MetricName("tensor2.saxpy.unsupported", metricTags)).mark();
            observe("saxpy", entry.getKey(), false, y.dType(), x.dType(), null, Map.of("mode", "scalar"));
        }
        throw new IllegalStateException("No tensor operations support saxpy");
    }

    public void saxpy(TensorRef alpha, TensorRef x, TensorRef y, int xOffset, int yOffset, int length,
            int alphaOffset, int xRowOffset, int batchSize) {
        Preconditions.checkArgument(alpha != null && x != null && y != null, "SAXPY tensors must be set");
        Preconditions.checkArgument(alpha.dims() == 2 && x.dims() == 2 && y.dims() == 2
                        && y.shape().first() == 1,
                "Batch SAXPY requires 2D tensors and one-row y");
        Preconditions.checkArgument(alphaOffset >= 0 && batchSize >= 0
                        && alphaOffset + batchSize <= alpha.shape().last(),
                "SAXPY alpha range is out of bounds");
        Preconditions.checkArgument(xRowOffset >= 0 && xRowOffset + batchSize <= x.shape().first(),
                "SAXPY x row range is out of bounds");
        Preconditions.checkArgument(xOffset >= 0 && yOffset >= 0 && length >= 0
                        && xOffset + length <= x.shape().last()
                        && yOffset + length <= y.shape().last(),
                "SAXPY range is out of bounds");
        for (Map.Entry<TensorProviderKind, TensorOps> entry : tensorOperations.entrySet()) {
            Map<String, String> metricTags = new HashMap<>();
            metricTags.put(TENSOR_OP_KEY, entry.getKey().name());
            metricTags.put("mode", "batch");
            Timer timer = metricRegistry.timer(new MetricName("tensor2.saxpy.time", metricTags));
            long startNanos = System.nanoTime();
            if (entry.getValue().saxpy(alpha, x, y, xOffset, yOffset, length, alphaOffset, xRowOffset,
                    batchSize).isRight()) {
                metricRegistry.meter(new MetricName("tensor2.saxpy", metricTags)).mark();
                timer.update(System.nanoTime() - startNanos, TimeUnit.NANOSECONDS);
                observe("saxpy", entry.getKey(), true, y.dType(), x.dType(), alpha.dType(), Map.of("mode", "batch"));
                return;
            }
            metricRegistry.meter(new MetricName("tensor2.saxpy.unsupported", metricTags)).mark();
            observe("saxpy", entry.getKey(), false, y.dType(), x.dType(), alpha.dType(), Map.of("mode", "batch"));
        }
        throw new IllegalStateException("No tensor operations support batch saxpy");
    }

    public void scale(Scale scale) {
        scale(scale, Map.of());
    }

    public void scale(Scale scale, Map<String, String> tags) {
        validateScale(scale);
        for (Map.Entry<TensorProviderKind, TensorOps> entry : tensorOperations.entrySet()) {
            if (scaleWithProvider(scale, tags, entry.getKey(), entry.getValue())) {
                return;
            }
        }
        throw new IllegalStateException("No tensor operations support scale");
    }

    public boolean scale(Scale scale, Map<String, String> tags, TensorProviderKind kind) {
        validateScale(scale);
        TensorOps ops = tensorOperations.get(java.util.Objects.requireNonNull(kind, "kind"));
        if (ops == null) {
            throw new IllegalStateException("No tensor operations registered for " + kind);
        }
        return scaleWithProvider(scale, tags, kind, ops);
    }

    private void validateScale(Scale scale) {
        TensorRef target = scale.getTarget();
        Preconditions.checkArgument(target != null, "Target tensor must be set");
        Preconditions.checkArgument(scale.getOffset() >= 0 && scale.getLength() >= 0
                && scale.getOffset() + scale.getLength() <= target.shape().last(), "Scale window out of bounds");
    }

    private boolean scaleWithProvider(Scale scale, Map<String, String> tags, TensorProviderKind kind, TensorOps ops) {
        TensorRef target = scale.getTarget();
        Map<String, String> metricTags = new HashMap<>(tags);
        metricTags.put(TENSOR_OP_KEY, kind.name());
        metricTags.put(LENGTH, String.valueOf(scale.getLength()));
        metricTags.put(TENSOR_TYPE, scale.getTarget().dType().name());
        Timer timer = metricRegistry.timer(new MetricName("tensor2.scale.time", metricTags));
        long startNanos = System.nanoTime();
        Either<OpSupport, Void> result = ops.scale(scale.getFactor(), target, scale.getOffset(), scale.getLength(),
                scale.getThreading());
        if (result.isRight()) {
            metricRegistry.meter(new MetricName("tensor2.scale", metricTags)).mark();
            timer.update(System.nanoTime() - startNanos, TimeUnit.NANOSECONDS);
            observe("scale", kind, true, target.dType(), target.dType(), null, tags);
            return true;
        }
        observe("scale", kind, false, target.dType(), target.dType(), null, tags);
        return false;
    }

    private void observe(String operation, TensorProviderKind kind, boolean supported, DType outputType,
            DType inputType, DType weightType, Map<String, String> tags) {
        providerObserver.accept(new ProviderEvent(operation, kind, supported, outputType, inputType, weightType, tags));
    }

    public TensorRef to(TensorRef a, String device){
        Preconditions.checkArgument(a != null, "Source tensor must be set");
        Preconditions.checkArgument(device != null && !device.isBlank(), "Device must be set");
        if (a.device().equals(device)) {
            return a;
        }
        TensorRef output = allocate(a.dType(), a.shape(), device);
        try {
            long bytes = a.dType() == DType.Q4
                    ? a.shape().size() / 2L
                    : a.shape().size() * (long) a.dType().size();
            if ("cpu".equals(a.device())) {
                allocator.upload(output, a.memorySegment().asSlice(a.memorySegmentOffset(0), bytes), bytes);
                copySidecar(a, output, a.dType() == DType.I8 ? Q8Layout.SCALE_SIDECAR :
                        a.dType() == DType.Q4 ? Q4Layout.SCALE_SIDECAR : null, true);
            } else if ("cpu".equals(device)) {
                allocator.download(a, output.memorySegment().asSlice(output.memorySegmentOffset(0), bytes), bytes);
                copySidecar(a, output, a.dType() == DType.I8 ? Q8Layout.SCALE_SIDECAR :
                        a.dType() == DType.Q4 ? Q4Layout.SCALE_SIDECAR : null, false);
            } else {
                throw new UnsupportedOperationException("Only CPU/GPU transfers are supported currently");
            }
            return output;
        } catch (RuntimeException e) {
            output.close();
            throw e;
        }
    }

    private void copySidecar(TensorRef source, TensorRef target, String name, boolean upload) {
        if (name == null) return;
        TensorRef sourceScale = source.sidecar(name);
        TensorRef targetScale = target.sidecar(name);
        if (sourceScale == null || targetScale == null) return;
        long bytes = sourceScale.shape().size() * (long) sourceScale.dType().size();
        if (upload) {
            allocator.upload(targetScale,
                    sourceScale.memorySegment().asSlice(sourceScale.memorySegmentOffset(0), bytes), bytes);
        } else {
            allocator.download(sourceScale,
                    targetScale.memorySegment().asSlice(targetScale.memorySegmentOffset(0), bytes), bytes);
        }
    }
}
