package io.teknek.reckoning.model.qwen4;

import io.teknek.reckoning.generator2.SelfAttention2;
import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.tensor.kv.KvCacheSession;
import io.teknek.reckoning.tensor2.TensorRef;
import io.teknek.reckoning.generator.ForwardPhase;

import java.util.List;
import java.util.Optional;
import java.util.function.Consumer;

/**
 * Qwen4 Gated DeltaNet attention boundary.
 *
 * <p>The implementation must port the source causal convolution, chunked delta rule, recurrent
 * state, gated RMSNorm, and decode update. It intentionally does not inherit a KV-only attention
 * implementation.</p>
 */
public final class Qwen4MoeTextGatedDeltaNet implements SelfAttention2 {
    private final AbstractModel model;
    private final Qwen4MoeTextConfig config;
    private final int layerIndex;

    public Qwen4MoeTextGatedDeltaNet(AbstractModel model, Qwen4MoeTextConfig config, int layerIndex) {
        this.model = java.util.Objects.requireNonNull(model, "model");
        this.config = java.util.Objects.requireNonNull(config, "config");
        this.layerIndex = layerIndex;
        if (!config.isLinearAttentionLayer(layerIndex)) {
            throw new IllegalArgumentException("Qwen4 Gated DeltaNet requires a linear_attention layer: "
                    + layerIndex);
        }
    }

    @Override
    public TensorRef forward(TensorRef input, int startPosition, KvCacheSession kvSession,
            Optional<Consumer<List<TensorRef>>> tensorReducer, ForwardPhase phase) {
        throw unsupported();
    }

    private UnsupportedOperationException unsupported() {
        return new UnsupportedOperationException("Qwen4 Gated DeltaNet execution is not implemented yet "
                + "for layer " + layerIndex + " (" + config.layerTypes.get(layerIndex) + ")");
    }
}
