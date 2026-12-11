package io.teknek.reckoning.tensor2;

import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;

import java.util.Map;
import java.util.Objects;

record TensorRefState(
        LeaseState leaseState,
        Allocator allocator,
        Tensor underlying,
        TensorShape shape,
        DType dType,
        int stride,
        int storageOffset,
        int[] strides,
        String device,
        Map<String, TensorRef> sidecars,
        boolean canonicalQuantizedLayout,
        TensorRefState previous
) {
    TensorRefState {
        Objects.requireNonNull(leaseState, "leaseState");
        strides = strides == null ? null : java.util.Arrays.copyOf(strides, strides.length);
        sidecars = sidecars == null ? Map.of() : Map.copyOf(sidecars);
    }

    TensorRefState(LeaseState leaseState, Allocator allocator, Tensor underlying, TensorShape shape,
            DType dType, int stride, String device, Map<String, TensorRef> sidecars, TensorRefState previous) {
        this(leaseState, allocator, underlying, shape, dType, stride, 0,
                shape == null ? null : TensorLayouts.strides(shape, stride), device, sidecars, true, previous);
    }

    @Override
    public int[] strides() {
        return strides == null ? null : java.util.Arrays.copyOf(strides, strides.length);
    }

    static TensorRefState closed(TensorRefState previous) {
        return new TensorRefState(LeaseState.UNUSED, null, null, null, null, 0, 0, null, null, Map.of(), false,
                previous);
    }
}
