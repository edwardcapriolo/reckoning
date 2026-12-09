package io.teknek.reckoning.model.spark;

import io.dropwizard.metrics5.Timer;
import io.teknek.reckoning.generator.ForwardPhase;
import io.teknek.reckoning.generator2.FeedForward2;
import io.teknek.reckoning.generator2.ForwardContext;
import io.teknek.reckoning.generator2.LayerDebugStages;
import io.teknek.reckoning.generator2.LayerNorm2;
import io.teknek.reckoning.generator2.TransformerBlock2;
import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.tensor.kv.KvCacheSession;
import io.teknek.reckoning.tensor2.TensorRef;

import java.util.List;
import java.util.Optional;
import java.util.function.Consumer;

/** Spark 2.5 decoder block with Spark's per-forward attention context. */
public final class Spark2_5TransformerBlock2 extends TransformerBlock2 {
    private final LayerNorm2 inputLayerNorm;
    private final Spark2_5Attention attention;
    private final LayerNorm2 postAttentionLayerNorm;
    private final FeedForward2 feedForward;

    public Spark2_5TransformerBlock2(AbstractModel model, int layerIndex, LayerNorm2 inputLayerNorm,
            Spark2_5Attention attention, LayerNorm2 postAttentionLayerNorm, FeedForward2 feedForward) {
        super(model, layerIndex, Optional.of(inputLayerNorm), attention, Optional.empty(),
                Optional.of(postAttentionLayerNorm), feedForward, Optional.empty(), Optional.empty());
        this.inputLayerNorm = java.util.Objects.requireNonNull(inputLayerNorm, "inputLayerNorm");
        this.attention = java.util.Objects.requireNonNull(attention, "attention");
        this.postAttentionLayerNorm = java.util.Objects.requireNonNull(postAttentionLayerNorm,
                "postAttentionLayerNorm");
        this.feedForward = java.util.Objects.requireNonNull(feedForward, "feedForward");
    }

    @Override
    public TensorRef forward(TensorRef hiddenStates, TensorRef perLayerInput, int startPosition,
            KvCacheSession kvSession, Optional<Consumer<List<TensorRef>>> tensorReducer, ForwardPhase phase,
            int batchSize, int sequenceLength, int[] attentionMask, ForwardContext context) {
        Timer timer = io.teknek.reckoning.model.InferenceProfiler.timer(model.getMetricRegistry(),
                "transformerblock.forward");
        try (Timer.Context ignored = timer.time()) {
            TensorRef residual = hiddenStates;
            TensorRef preAttention = inputLayerNorm.forward(hiddenStates);
            TensorRef postAttention;
            try (AbstractModel.TensorRefLease projectionInput = preAttentionProjectionInput(preAttention)) {
                postAttention = attention.forward(projectionInput.tensor(), startPosition, kvSession,
                        tensorReducer, phase, batchSize, sequenceLength, attentionMask, context);
            }

            emit(LayerDebugStages.POST_ATTENTION_NORM, postAttention);
            applyResidual(postAttention, residual, LayerDebugStages.POST_ATTENTION_RESIDUAL);
            emit(LayerDebugStages.POST_ATTENTION_RESIDUAL, postAttention);

            TensorRef preFeedForward = postAttentionLayerNorm.forward(postAttention);
            emit(LayerDebugStages.PRE_FF_NORM, preFeedForward);
            TensorRef postFeedForward;
            try (AbstractModel.TensorRefLease projectionInput = preFFProjectionInput(preFeedForward)) {
                postFeedForward = feedForward.forward(projectionInput.tensor(), tensorReducer, phase);
            }
            emit(LayerDebugStages.POST_FF_OUTPUT, postFeedForward);

            applyResidual(postFeedForward, postAttention, LayerDebugStages.POST_FF_RESIDUAL);
            emit(LayerDebugStages.POST_FF_RESIDUAL, postFeedForward);

            if (preAttention != residual) {
                preAttention.close();
            }
            postAttention.close();
            preFeedForward.close();
            return postFeedForward;
        }
    }
}
