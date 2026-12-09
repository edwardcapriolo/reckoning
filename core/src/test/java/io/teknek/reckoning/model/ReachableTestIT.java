package io.teknek.reckoning.model;

import com.google.common.base.Preconditions;
import io.dropwizard.metrics5.MetricRegistry;
import io.dropwizard.metrics5.Timer;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.generator.*;
import io.teknek.reckoning.generator2.ForwardContext;
import io.teknek.reckoning.generator2.TransformerBlock2;
import io.teknek.reckoning.grace.PreTrainedTokenizer;
import io.teknek.reckoning.guided.LogitsProcessorRef;
import io.teknek.reckoning.math.WrappedForkJoinPool;
import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.model.AutoModelForCausaLm;
import io.teknek.reckoning.model.InferenceProfiler;
import io.teknek.reckoning.model.RopeStorageMode;
import io.teknek.reckoning.model.llama.LlamaModel;
import io.teknek.reckoning.model.spark.Spark2_5Config;
import io.teknek.reckoning.model.spark.Spark2_5ForwardContext;
import io.teknek.reckoning.model.spark.Spark2_5Model;
import io.teknek.reckoning.model.spark.Spark2_5RopeCache;
import io.teknek.reckoning.model.tensorparallel.TensorParallelCollectives;
import io.teknek.reckoning.model.tensorparallel.TensorParallelContext;
import io.teknek.reckoning.safetensors.Config;
import io.teknek.reckoning.safetensors.WeightLoader;
import io.teknek.reckoning.safetensors.fetch.ModelFetcher;
import io.teknek.reckoning.safetensors.prompt.PromptContext;
import io.teknek.reckoning.tensor.KvBufferCacheSettings;
import io.teknek.reckoning.tensor.kv.KvCacheSession;
import io.teknek.reckoning.tensor2.Lighter;
import io.teknek.reckoning.tensor2.TensorRef;
import io.teknek.reckoning.tensorlib.PlannedTensorRef;
import io.teknek.reckoning.toolcallparser.ToolCallParser;
import io.teknek.sketches.SketchesSettings;
import org.jspecify.annotations.NonNull;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

import java.util.*;
import java.util.function.Consumer;

class MyModel extends Spark2_5Model {

    public MyModel(InferenceType inferenceType, Config config, WeightLoader weights, PreTrainedTokenizer tokenizer, DType workingMemoryDType, DType workingQType, Optional<DType> modelQType, MetricRegistry metricRegistry, KvBufferCacheSettings kvBufferCacheSettings, ToolCallParser toolCallParser, WrappedForkJoinPool pool, TensorParallelContext tensorParallelContext, TensorParallelCollectives tensorParallelCollectives, Optional<DType> outputHeadQuantization, Lighter lighter) {
        super(inferenceType, config, weights, tokenizer, workingMemoryDType, workingQType, modelQType, metricRegistry, kvBufferCacheSettings, toolCallParser, pool, tensorParallelContext, tensorParallelCollectives, outputHeadQuantization, lighter);
    }


    @Override
    protected TransformerBlock2[] loadTransformerBlockWeights2() {
        return super.loadTransformerBlockWeights2();
    }

    @Override
    public PlannedTensorRef forward(PlannedTensorRef embedding, int startPos, KvCacheSession pastKeyValues,
                                    Optional<Consumer<List<TensorRef>>> tensorReducer, ForwardPhase phase,
                                    int batchSize, int sequenceLength, int[] attentionMask, ForwardContext ignored) {
        Spark2_5Config sparkConfig = (Spark2_5Config) config;
        try (Spark2_5RopeCache cache = Spark2_5RopeCache.create(sparkConfig, startPos, sequenceLength, lighter)) {
            Spark2_5ForwardContext context = new Spark2_5ForwardContext(cache, positions(startPos, sequenceLength), attentionMask);
            // copy of abstractmodel forward
            Preconditions.checkState(transformerBlocks2 != null, "TensorRef transformer blocks are not initialized");
            try (Timer.Context ignored2 = InferenceProfiler.timer(metricRegistry, "abstractmodel.forward_layers").time()) {
                emitLayerDebug(-1, "input", embedding.tensor());
                for (int layer = 0; layer < config.numberOfLayers; layer++) {
                    throwIfGenerationInterrupted();
                    TensorRef input = embedding.tensor();
                    TensorRef output = transformerBlocks2[layer].forward(input, startPos, pastKeyValues, tensorReducer, phase,
                            batchSize, sequenceLength, attentionMask, context);
                    embedding = new PlannedTensorRef(output, embedding.plan());
                    input.close();
                    emitLayerDebug(layer, "layer_output", output);
                }
                return embedding;
            }

        }
    }

    @Override
    public EmbedInput loadInputWeights() {
        embedTokenWeightsRef = registerModelTensorRef(weights.loadRef("model.embedding.weight"));
        return new EmbedInput(this) {
            @Override
            public TensorRef inputTokenToEmbedding(int inputToken, int unusedPosition) {
                try (TensorRef row = embedTokenWeightsRef.slice(inputToken)) {
                    TensorRef embedding = makeDenseTensorRef(1, config.embeddingLength);
                    if (row.dType() == embedding.dType()) {
                        lighter.copy(row, 0, embedding, 0, config.embeddingLength);
                    } else {
                        lighter.reshape(row, embedding);
                    }
                    return embedding;
                }
            }
        };
    }

    @Override
    public Response generate(UUID sessionId, PromptContext promptContext, GeneratorParameters generatorParameters,
                             GenerateEvent eventFired) {
        return new MyDefaultCausalLanguageModel(this, new LocalGenerationBackend(this))
                .generate(sessionId, promptContext, generatorParameters, eventFired);
    }

    @Override
    public GenerationStream generateStream(UUID sessionId, PromptContext promptContext, GeneratorParameters generatorParameters) {
        return new MyDefaultCausalLanguageModel(this, new LocalGenerationBackend(this))
                .generateStream(sessionId, promptContext, generatorParameters);
    }
}

class MyDefaultCausalLanguageModel extends DefaultCausalLanguageModel {

    public MyDefaultCausalLanguageModel(AbstractModel coordinatorModel, GenerationBackendRef backend) {
        super(coordinatorModel, backend);
    }

    @Override
    public GenerationStream generateStream(UUID sessionId, PromptContext promptContext,
                                           GeneratorParameters generatorParameters) {
        return new GenerationEngineRef(){
            @Override
            public SamplerReturn sampleWithProcessor(AbstractModel model, GeneratorParameters parameters,
                                                     TensorRef output, TensorRef logits, TensorRef argMaxScratch,
                                                     ResponseContext responseContext, Random random, Optional<LogitsProcessorRef> processor) {
                SamplerReturn ret = super.sampleWithProcessor(model, parameters, output, logits, argMaxScratch, responseContext, random, processor);
                System.out.println("intercepted sample B " + ret);
                return ret;
            }
        }.generateStream(
                coordinatorModel, backend, sessionId, promptContext, generatorParameters);

    }
}

@Tag("large-model")
public class ReachableTestIT {

    @Test
    public void gemmaAlbanyFirstTokens() {

        AutoModelForCausaLm.Builder builder = getBuilder();
        builder.withRopeStorageMode(RopeStorageMode.ON_DEMAND);

        try (AbstractModel model = builder.buildLocalTransformerModel()) {
            boolean profiling = InferenceProfiler.isEnabled();
            InferenceProfiler.setEnabled(true);
            InferenceProfiler.reset();
            try {
                PromptContext prompt = model.promptSupport().orElseThrow().builder()
                        .addUserMessage("What is the capital of New York, USA?").build();
                GenerationStream stream = model.generateStream(UUID.randomUUID(), prompt, new GeneratorParameters()
                        .withMaxTokens(20)
                        .withTemperature(0.0f));
                Iterator<GeneratedToken> iter = stream.iterator();
                while (iter.hasNext()){
                    GeneratedToken t = iter.next();
                    System.out.println(t.token() + " " + t.text());
                }
                InferenceProfiler.printSummary("spark-first-tokens", 40);
            } finally {
                InferenceProfiler.setEnabled(profiling);
            }
        }
    }

    private static AutoModelForCausaLm.@NonNull Builder getBuilder() {
        ModelFetcher mf = new ModelFetcher("edwardcapriolo", "Spark-X2.6-1.7B-JQ4") ;
        AutoModelForCausaLm.Builder builder = new AutoModelForCausaLm.Builder(mf) {
            public AbstractModel newModel(String modelType, AbstractModel.InferenceType inferenceType, Config config,
                                          WeightLoader weightLoader, PreTrainedTokenizer tokenizer) {
                Optional<DType> effectiveModelQType = quantizeOnDemand.map(QuantizeOnDemand::targetType);
                return new MyModel(inferenceType, config, weightLoader, tokenizer, workingMem,
                        workingQuant, effectiveModelQType, mr, settings, toolCallParser, pool, tensorParallelContext,
                        tensorParallelCollectives, outputHeadQuantization, lighter);
            }
        };
        return builder;
    }
}
