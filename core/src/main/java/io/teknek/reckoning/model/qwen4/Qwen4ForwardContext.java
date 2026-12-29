package io.teknek.reckoning.model.qwen4;

import io.teknek.reckoning.generator2.ForwardContext;

import java.util.Objects;

/** Forward context carrying request-local Qwen4 recurrent state through transformer blocks. */
public final class Qwen4ForwardContext implements ForwardContext, AutoCloseable {
    private final Qwen4ConvolutionState convolutionState;

    public Qwen4ForwardContext(Qwen4ConvolutionState convolutionState) {
        this.convolutionState = Objects.requireNonNull(convolutionState, "convolutionState");
    }

    public Qwen4ConvolutionState convolutionState() {
        return convolutionState;
    }

    @Override
    public void close() {
        convolutionState.close();
    }
}
