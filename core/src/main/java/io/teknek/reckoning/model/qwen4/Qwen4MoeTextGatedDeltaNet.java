package io.teknek.reckoning.model.qwen4;

import io.teknek.reckoning.generator2.SelfAttention2;
import io.teknek.reckoning.generator2.ForwardContext;
import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.tensor.kv.KvCacheSession;
import io.teknek.reckoning.tensor2.TransposeView;
import io.teknek.reckoning.tensor2.Conv1D;
import io.teknek.reckoning.tensor2.CompositeOps;
import io.teknek.reckoning.tensor2.ReshapeView;
import io.teknek.reckoning.tensor2.TensorRef;
import io.teknek.reckoning.tensor.TensorShape;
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
    private final TensorRef conv1dWeight;
    private final TensorRef conv1dBias;

    public Qwen4MoeTextGatedDeltaNet(AbstractModel model, Qwen4MoeTextConfig config, int layerIndex,
            TensorRef inProjQkv, TensorRef inProjZ, TensorRef inProjB, TensorRef inProjA,
            TensorRef conv1dWeight, TensorRef conv1dBias) {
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
        this.conv1dWeight = java.util.Objects.requireNonNull(conv1dWeight,
                "linear_attn.conv1d.weight");
        if (conv1dWeight.dims() != 3
                || conv1dWeight.shape().dim(0) != outputWidth
                || conv1dWeight.shape().dim(1) != 1
                || conv1dWeight.shape().dim(2) != config.linearConvKernelDim) {
            throw new IllegalArgumentException("linear_attn.conv1d.weight must have shape ["
                    + outputWidth + ", 1, " + config.linearConvKernelDim + "] but got "
                    + conv1dWeight.shape());
        }
        if (conv1dBias != null) {
            if (conv1dBias.dims() != 1 || conv1dBias.shape().dim(0) != outputWidth) {
                throw new IllegalArgumentException("linear_attn.conv1d.bias must have shape ["
                        + outputWidth + "] but got " + conv1dBias.shape());
            }
        }
        this.conv1dBias = conv1dBias;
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

    /** Produces the channel-first rank-3 input expected by causal Conv1D. */
    TensorRef projectQkvForCausalConv(TensorRef hiddenStates) {
        return transposeMixedQkvForCausalConv(projectQkv(hiddenStates));
    }

    /** Runs the source causal convolution and returns sequence-last QKV values. */
    TensorRef causalConv1dForward(TensorRef mixedQkv, Qwen4ForwardContext context) {
        if (mixedQkv.dims() != 3) {
            throw new IllegalArgumentException("Expected mixed_qkv rank 3 but got " + mixedQkv.shape());
        }
        TensorRef channelFirst = transposeMixedQkvForCausalConv(mixedQkv);
        TensorRef current = model.getLighter().contiguous(channelFirst);
        TensorRef state = context.convolutionState().state(layerIndex);
        int batch = current.shape().dim(0);
        int channels = current.shape().dim(1);
        int sequence = current.shape().dim(2);
        int stateLength = state.shape().dim(2);
        int combinedLength = stateLength + sequence;
        TensorRef combined = model.makeDenseTensorRef(batch, channels, combinedLength);
        try {
            for (int b = 0; b < batch; b++) {
                for (int channel = 0; channel < channels; channel++) {
                    int stateOffset = (b * channels + channel) * stateLength;
                    int currentOffset = (b * channels + channel) * sequence;
                    int combinedOffset = (b * channels + channel) * combinedLength;
                    model.getLighter().copy(state, stateOffset, combined, combinedOffset, stateLength);
                    model.getLighter().copy(current, currentOffset, combined,
                            combinedOffset + stateLength, sequence);
                    model.getLighter().copy(combined, combinedOffset + sequence, state, stateOffset, stateLength);
                }
            }
            final TensorRef bias = conv1dBias == null ? null
                    : model.getLighter().view(new ReshapeView().source(conv1dBias)
                            .shape(TensorShape.of(1, channels)));
            try (bias) {
                TensorRef convolved = model.getLighter().conv1d(new Conv1D()
                        .input(combined)
                        .weight(conv1dWeight)
                        .bias(bias)
                        .groups(channels));
                TensorRef activationInput = model.getLighter().view(new ReshapeView()
                        .source(convolved)
                        .shape(TensorShape.of(batch * channels, sequence)));
                try (activationInput) {
                    new CompositeOps(model.getLighter()).silu(activationInput);
                }
                return model.getLighter().view(new TransposeView().source(convolved).dimensions(1, 2));
            }
        } finally {
            current.close();
            channelFirst.close();
            combined.close();
        }
    }

    /** Swaps sequence and channel axes for the causal convolution without copying storage. */
    TensorRef transposeMixedQkvForCausalConv(TensorRef mixedQkv) {
        if (mixedQkv.dims() != 3) {
            throw new IllegalArgumentException("Expected mixed_qkv rank 3 but got "
                    + mixedQkv.shape());
        }
        return model.getLighter().view(new TransposeView()
                .source(mixedQkv)
                .dimensions(1, 2));
    }

    @Override
    public TensorRef forward(TensorRef input, int startPosition, KvCacheSession kvSession,
            Optional<Consumer<List<TensorRef>>> tensorReducer, ForwardPhase phase) {
        throw unsupported();
    }

    @Override
    public TensorRef forward(TensorRef input, int startPosition, KvCacheSession kvSession,
            Optional<Consumer<List<TensorRef>>> tensorReducer, ForwardPhase phase, int batchSize,
            int sequenceLength, int[] attentionMask, ForwardContext context) {
        if (!(context instanceof Qwen4ForwardContext)) {
            throw new IllegalArgumentException("Qwen4 Gated DeltaNet requires Qwen4ForwardContext");
        }
        throw unsupported();
    }

    private UnsupportedOperationException unsupported() {
        return new UnsupportedOperationException("Qwen4 Gated DeltaNet execution is not implemented yet "
                + "for layer " + layerIndex + " (" + config.layerTypes.get(layerIndex) + ")");
    }
}
