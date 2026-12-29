package io.teknek.reckoning.model.qwen4;

import io.dropwizard.metrics5.MetricRegistry;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.generator2.TransformerBlock2;
import io.teknek.reckoning.grace.PreTrainedTokenizer;
import io.teknek.reckoning.math.WrappedForkJoinPool;
import io.teknek.reckoning.model.llama.LlamaModel;
import io.teknek.reckoning.model.tensorparallel.TensorParallelCollectives;
import io.teknek.reckoning.model.tensorparallel.TensorParallelContext;
import io.teknek.reckoning.safetensors.Config;
import io.teknek.reckoning.safetensors.WeightLoader;
import io.teknek.reckoning.tensor.KvBufferCacheSettings;
import io.teknek.reckoning.tensor2.TensorRef;
import io.teknek.reckoning.tensor2.Lighter;
import io.teknek.reckoning.toolcallparser.ToolCallParser;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;
import java.util.stream.IntStream;

/**
 * Qwen4 text model root and checkpoint-topology loader.
 *
 * <p>This first slice deliberately loads every real layer tensor by canonical checkpoint name and
 * stops before constructing execution blocks. Qwen4 tensors must not be routed through Qwen3 or
 * ordinary Llama blocks because the layer contains hybrid attention, PLE, hyper-connections, and
 * packed experts.</p>
 */
public final class Qwen4MoeTextModel extends LlamaModel {
    private Map<Integer, Map<String, TensorRef>> layerWeights;

    public Qwen4MoeTextModel(InferenceType inferenceType, Config config, WeightLoader weights,
            PreTrainedTokenizer tokenizer, DType workingDType, DType workingQType, Optional<DType> modelQType,
            MetricRegistry metricRegistry, KvBufferCacheSettings kvBufferCacheSettings,
            ToolCallParser toolCallParser, WrappedForkJoinPool pool, TensorParallelContext tensorParallelContext,
            TensorParallelCollectives tensorParallelCollectives, Optional<DType> outputHeadQuantization,
            Lighter lighter) {
        super(inferenceType, config, weights, tokenizer, workingDType, workingQType, modelQType,
                metricRegistry, kvBufferCacheSettings, toolCallParser, pool, tensorParallelContext,
                tensorParallelCollectives, outputHeadQuantization, lighter);
    }

    @Override
    protected boolean supportsLoraHotSwap() {
        return false;
    }

    @Override
    protected boolean usesTensorRefExecution() {
        return true;
    }

    @Override
    public io.teknek.reckoning.generator2.ForwardContext newForwardContext(UUID sessionId, int batchSize) {
        return new Qwen4ForwardContext(new Qwen4ConvolutionState(this, (Qwen4MoeTextConfig) config,
                sessionId, batchSize));
    }

    @Override
    protected TransformerBlock2[] loadTransformerBlockWeights2() {
        if (layerWeights == null) {
            layerWeights = new LinkedHashMap<>();
        }
        Qwen4MoeTextConfig qwen4Config = (Qwen4MoeTextConfig) config;
        TransformerBlock2[] blocks = new TransformerBlock2[config.numberOfLayers];
        IntStream.range(0, config.numberOfLayers).parallel().forEach(layerIndex -> {
            String prefix = "model.layers." + layerIndex + ".";
            Map<String, TensorRef> loaded = new LinkedHashMap<>();
            weights.tensorInfoMap().keySet().stream()
                    .filter(name -> name.startsWith(prefix))
                    .sorted()
                    .forEach(name -> loaded.put(name, registerModelTensorRef(weights.loadRef(name))));
            if (loaded.isEmpty()) {
                throw new IllegalArgumentException("No Qwen4 tensors found for layer " + layerIndex);
            }
            synchronized (layerWeights) {
                layerWeights.put(layerIndex, Map.copyOf(loaded));
            }

            io.teknek.reckoning.generator2.SelfAttention2 attention = qwen4Config.isLinearAttentionLayer(layerIndex)
                    ? new Qwen4MoeTextGatedDeltaNet(this, qwen4Config, layerIndex,
                            loaded.get(prefix + "linear_attn.in_proj_qkv.weight"),
                            loaded.get(prefix + "linear_attn.in_proj_z.weight"),
                            loaded.get(prefix + "linear_attn.in_proj_b.weight"),
                            loaded.get(prefix + "linear_attn.in_proj_a.weight"),
                            loaded.get(prefix + "linear_attn.conv1d.weight"),
                            loaded.get(prefix + "linear_attn.conv1d.bias"))
                    : new Qwen4MoeTextAttention(this, qwen4Config, layerIndex);
            blocks[layerIndex] = new Qwen4MoeTextDecoderLayer(this, qwen4Config, layerIndex,
                    attention, new Qwen4MoeTextSparseMoeBlock(this, qwen4Config, layerIndex));
        });
        return blocks;
    }

    public Map<Integer, Map<String, TensorRef>> layerWeights() {
        return Map.copyOf(layerWeights);
    }
}
