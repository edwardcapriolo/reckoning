package io.teknek.reckoning.model.spark;

import io.teknek.reckoning.generator2.MLPBlock2;
import io.teknek.reckoning.generator2.RmsNorm2;
import io.teknek.reckoning.generator2.TransformerBlock2;
import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.tensor2.Lighter;

import java.util.Optional;

/** Spark transformer block composition using the shared residual block flow. */
final class Spark2_5BlockFactory {
    private Spark2_5BlockFactory() {
    }

    static TransformerBlock2 create(AbstractModel model, Spark2_5Config config, int layerIndex,
            Spark2_5LayerWeights weights, Lighter lighter) {
        String layerType = config.layerTypes.get(layerIndex);
        Spark2_5Attention attention = new Spark2_5Attention(model, config, layerIndex, layerType,
                weights.qkvProjection, weights.attentionGate, weights.outputProjection,
                new Spark2_5Rope(config, layerType, lighter), lighter);
        MLPBlock2 mlp = new MLPBlock2(model, weights.gateProjection, weights.upProjection,
                weights.downProjection, lighter);
        return new Spark2_5TransformerBlock2(model, layerIndex,
                new RmsNorm2(model, weights.inputLayerNorm, 0.0f),
                attention,
                new RmsNorm2(model, weights.postAttentionLayerNorm, 0.0f),
                mlp);
    }
}
