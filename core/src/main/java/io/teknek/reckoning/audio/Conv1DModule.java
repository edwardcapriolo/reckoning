package io.teknek.reckoning.audio;

import io.teknek.reckoning.tensor2.TensorRef;
import io.teknek.reckoning.tensor2.Lighter;
import io.teknek.reckoning.tensor2.Conv1D;

import java.util.Optional;

/*
nn.Conv1d(
    in_channels,
    out_channels,
    kernel_size,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
    bias=True
)
 */
/** Wav2Vec2-owned Conv1D module. Numerical execution is delegated to tensor2. */
public final class Conv1DModule {
    private final TensorRef weight;
    private final Optional<TensorRef> bias;
    private final int stride;
    private final int padding;
    private final int dilation;
    private final int groups;
    private final Lighter lighter;

    public Conv1DModule(
            TensorRef weight,
            Optional<TensorRef> bias,
            int stride,
            int padding,
            int dilation,
            int groups,
            Lighter lighter) {
        this.weight = weight;
        this.bias = bias;
        this.stride = stride;
        this.padding = padding;
        this.dilation = dilation;
        this.groups = groups;
        this.lighter = lighter;
    }

    public TensorRef forward(TensorRef input) {
        return lighter.conv1d(new Conv1D()
                .input(input)
                .weight(weight)
                .bias(bias.orElse(null))
                .stride(stride)
                .padding(padding)
                .dilation(dilation)
                .groups(groups));
    }
}
