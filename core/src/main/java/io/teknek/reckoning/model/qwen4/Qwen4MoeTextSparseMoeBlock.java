package io.teknek.reckoning.model.qwen4;

import io.teknek.reckoning.generator.ForwardPhase;
import io.teknek.reckoning.generator2.FeedForward2;
import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.tensor2.TensorRef;

import java.util.List;
import java.util.Optional;
import java.util.function.Consumer;

/**
 * Qwen4 packed routed-expert plus gated shared-expert boundary.
 *
 * <p>The eventual implementation must load packed {@code gate_up_proj}/{@code down_proj} tensors,
 * route tokens through the Qwen4 router, accumulate routed expert outputs, and add the sigmoid-gated
 * shared expert. It intentionally does not reuse Qwen3's one-tensor-per-expert layout.</p>
 */
public final class Qwen4MoeTextSparseMoeBlock implements FeedForward2 {
    private final AbstractModel model;
    private final Qwen4MoeTextConfig config;
    private final int layerIndex;

    public Qwen4MoeTextSparseMoeBlock(AbstractModel model, Qwen4MoeTextConfig config, int layerIndex) {
        this.model = java.util.Objects.requireNonNull(model, "model");
        this.config = java.util.Objects.requireNonNull(config, "config");
        this.layerIndex = layerIndex;
        if (config.numExperts < 1 || config.numExpertsPerToken < 1
                || config.numExpertsPerToken > config.numExperts) {
            throw new IllegalArgumentException("Invalid Qwen4 MoE routing configuration");
        }
    }

    @Override
    public TensorRef forward(TensorRef input, Optional<Consumer<List<TensorRef>>> tensorReducer) {
        throw new UnsupportedOperationException("Qwen4 packed MoE execution is not implemented yet for layer "
                + layerIndex + " with " + config.numExperts + " experts");
    }

    @Override
    public TensorRef forward(TensorRef input, Optional<Consumer<List<TensorRef>>> tensorReducer,
            ForwardPhase phase) {
        return forward(input, tensorReducer);
    }
}
