package io.teknek.reckoning.model.qwen4;

import io.teknek.reckoning.generator.ForwardPhase;
import io.teknek.reckoning.generator2.FeedForward2;
import io.teknek.reckoning.generator2.ForwardContext;
import io.teknek.reckoning.generator2.LayerNorm2;
import io.teknek.reckoning.generator2.SelfAttention2;
import io.teknek.reckoning.generator2.TransformerBlock2;
import io.teknek.reckoning.tensor.kv.KvCacheSession;
import io.teknek.reckoning.tensor2.TensorRef;
import io.teknek.reckoning.model.AbstractModel;

import java.util.List;
import java.util.Optional;
import java.util.function.Consumer;

/**
 * Qwen4 per-layer decoder boundary.
 *
 * <p>This reuses the existing TransformerBlock2 ownership/lifecycle boundary, but does not inherit
 * its forward algorithm. Qwen4 must add PLE, four-stream hyper-connections, layer-type attention,
 * and the packed shared-expert branch before forwarding is enabled.</p>
 */
public final class Qwen4MoeTextDecoderLayer extends TransformerBlock2 {
    private final Qwen4MoeTextConfig config;
    private final int layerIndex;
    private final SelfAttention2 qwen4Attention;
    private final FeedForward2 qwen4Mlp;

    public Qwen4MoeTextDecoderLayer(AbstractModel model, Qwen4MoeTextConfig config, int layerIndex,
            LayerNorm2 inputNorm, SelfAttention2 attention, LayerNorm2 postAttentionNorm,
            FeedForward2 mlp) {
        super(model, layerIndex, Optional.of(inputNorm), attention, Optional.empty(),
                Optional.of(postAttentionNorm), mlp, Optional.empty(), Optional.empty());
        this.config = java.util.Objects.requireNonNull(config, "config");
        this.layerIndex = layerIndex;
        this.qwen4Attention = java.util.Objects.requireNonNull(attention, "attention");
        this.qwen4Mlp = java.util.Objects.requireNonNull(mlp, "mlp");
    }

    @Override
    public TensorRef forward(TensorRef hiddenStates, TensorRef perLayerInput, int startPosition,
            KvCacheSession kvSession, Optional<Consumer<List<TensorRef>>> tensorReducer,
            ForwardPhase phase, int batchSize, int sequenceLength, int[] attentionMask,
            ForwardContext context) {
        throw new UnsupportedOperationException("Qwen4 decoder-layer execution is not implemented yet for layer "
                + layerIndex + " (" + config.layerTypes.get(layerIndex) + ")");
    }
}
