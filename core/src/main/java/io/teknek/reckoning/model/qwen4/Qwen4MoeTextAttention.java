package io.teknek.reckoning.model.qwen4;

import io.teknek.reckoning.generator.ForwardPhase;
import io.teknek.reckoning.generator2.SelfAttention2;
import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.tensor.kv.KvCacheSession;
import io.teknek.reckoning.tensor2.TensorRef;

import java.util.List;
import java.util.Optional;
import java.util.function.Consumer;

/**
 * Qwen4 indexed full-attention boundary.
 *
 * <p>This is the Qwen Sparse Attention path, including the indexer, compressed key groups, bounded
 * selection, sparse KV gathering, partial RoPE, and causal attention. It is deliberately not an
 * alias for Qwen3's ordinary KV-cache attention.</p>
 */
public final class Qwen4MoeTextAttention implements SelfAttention2 {
    private final AbstractModel model;
    private final Qwen4MoeTextConfig config;
    private final int layerIndex;

    public Qwen4MoeTextAttention(AbstractModel model, Qwen4MoeTextConfig config, int layerIndex) {
        this.model = java.util.Objects.requireNonNull(model, "model");
        this.config = java.util.Objects.requireNonNull(config, "config");
        this.layerIndex = layerIndex;
        if (!config.isFullAttentionLayer(layerIndex)) {
            throw new IllegalArgumentException("Qwen4 indexed attention requires a full_attention layer: "
                    + layerIndex);
        }
    }

    @Override
    public TensorRef forward(TensorRef input, int startPosition, KvCacheSession kvSession,
            Optional<Consumer<List<TensorRef>>> tensorReducer, ForwardPhase phase) {
        throw unsupported();
    }

    private UnsupportedOperationException unsupported() {
        return new UnsupportedOperationException("Qwen4 indexed full-attention execution is not implemented yet "
                + "for layer " + layerIndex + " (" + config.layerTypes.get(layerIndex) + ")");
    }
}
