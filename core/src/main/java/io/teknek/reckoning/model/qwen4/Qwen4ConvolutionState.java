package io.teknek.reckoning.model.qwen4;

import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.tensor2.TensorRef;

import java.util.HashMap;
import java.util.Map;
import java.util.UUID;

/** Request-local rolling convolution history for Qwen4 linear-attention layers. */
public final class Qwen4ConvolutionState implements AutoCloseable {
    private final UUID sessionId;
    private final Map<Integer, TensorRef> states;

    Qwen4ConvolutionState(AbstractModel model, Qwen4MoeTextConfig config, UUID sessionId, int batchSize) {
        if (batchSize < 1) {
            throw new IllegalArgumentException("batchSize must be positive");
        }
        this.sessionId = java.util.Objects.requireNonNull(sessionId, "sessionId");
        this.states = new HashMap<>();
        int convDim = 2 * config.linearNumKeyHeads * config.linearKeyHeadDim
                + config.linearNumValueHeads * config.linearValueHeadDim;
        for (int layer = 0; layer < config.numberOfLayers; layer++) {
            if (config.isLinearAttentionLayer(layer)) {
                TensorRef state = model.makeDenseTensorRef(batchSize, convDim, config.linearConvKernelDim - 1);
                model.getLighter().clear(state);
                states.put(layer, state);
            }
        }
    }

    public UUID sessionId() {
        return sessionId;
    }

    TensorRef state(int layerIndex) {
        TensorRef state = states.get(layerIndex);
        if (state == null) {
            throw new IllegalArgumentException("No Qwen4 convolution state for layer " + layerIndex);
        }
        return state;
    }

    @Override
    public void close() {
        states.values().forEach(TensorRef::close);
        states.clear();
    }
}
