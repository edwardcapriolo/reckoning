package io.teknek.reckoning.model.qwen4;

import io.teknek.reckoning.generator2.SelfAttention2;
import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.tensor.kv.KvCacheSession;
import io.teknek.reckoning.tensor2.TensorRef;
import io.teknek.reckoning.generator2.LinearProjection;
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
    private final LinearProjection inProjQkv;
    private final LinearProjection inProjZ;
    private final LinearProjection inProjB;
    private final LinearProjection inProjA;

    public Qwen4MoeTextGatedDeltaNet(AbstractModel model, Qwen4MoeTextConfig config, int layerIndex,
            TensorRef inProjQkv, TensorRef inProjZ, TensorRef inProjB, TensorRef inProjA) {
        this.model = java.util.Objects.requireNonNull(model, "model");
        this.config = java.util.Objects.requireNonNull(config, "config");
        this.layerIndex = layerIndex;
        int inputWidth = config.embeddingLength;
        int outputWidth = 2 * config.linearNumKeyHeads * config.linearKeyHeadDim
                + config.linearNumValueHeads * config.linearValueHeadDim;
        this.inProjQkv = new LinearProjection(model, inProjQkv, inputWidth, outputWidth,
                "linear_attn.in_proj_qkv");
        this.inProjZ = new LinearProjection(model, inProjZ, inputWidth,
                config.linearNumValueHeads * config.linearValueHeadDim, "linear_attn.in_proj_z");
        this.inProjB = new LinearProjection(model, inProjB, inputWidth,
                config.linearNumValueHeads, "linear_attn.in_proj_b");
        this.inProjA = new LinearProjection(model, inProjA, inputWidth,
                config.linearNumValueHeads, "linear_attn.in_proj_a");
        if (!config.isLinearAttentionLayer(layerIndex)) {
                throw new IllegalArgumentException("Qwen4 Gated DeltaNet requires a "
                        + Qwen4MoeTextConfig.LINEAR_ATTENTION + " layer: "
                    + layerIndex);
        }
    }

    /** Implements the source {@code self.in_proj_qkv(hidden_states)} projection. */
    TensorRef projectQkv(TensorRef hiddenStates) {
        if (hiddenStates.shape().last() != config.embeddingLength) {
            throw new IllegalArgumentException("Expected hidden width " + config.embeddingLength
                    + " but got " + hiddenStates.shape().last());
        }
        return inProjQkv.forward(hiddenStates);
    }

    TensorRef projectZ(TensorRef hiddenStates) {
        return inProjZ.forward(hiddenStates);
    }

    TensorRef projectB(TensorRef hiddenStates) {
        return inProjB.forward(hiddenStates);
    }

    TensorRef projectA(TensorRef hiddenStates) {
        return inProjA.forward(hiddenStates);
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
