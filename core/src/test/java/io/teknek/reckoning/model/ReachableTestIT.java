package io.teknek.reckoning.model;

import io.dropwizard.metrics5.MetricRegistry;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.generator.EmbedInput;
import io.teknek.reckoning.generator.ForwardPhase;
import io.teknek.reckoning.generator.GeneratorParameters;
import io.teknek.reckoning.generator.Response;
import io.teknek.reckoning.generator2.ForwardContext;
import io.teknek.reckoning.grace.PreTrainedTokenizer;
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
import org.jspecify.annotations.NonNull;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Optional;
import java.util.UUID;
import java.util.function.Consumer;

class MyModel extends Spark2_5Model {

    public MyModel(InferenceType inferenceType, Config config, WeightLoader weights, PreTrainedTokenizer tokenizer, DType workingMemoryDType, DType workingQType, Optional<DType> modelQType, MetricRegistry metricRegistry, KvBufferCacheSettings kvBufferCacheSettings, ToolCallParser toolCallParser, WrappedForkJoinPool pool, TensorParallelContext tensorParallelContext, TensorParallelCollectives tensorParallelCollectives, Optional<DType> outputHeadQuantization, Lighter lighter) {
        super(inferenceType, config, weights, tokenizer, workingMemoryDType, workingQType, modelQType, metricRegistry, kvBufferCacheSettings, toolCallParser, pool, tensorParallelContext, tensorParallelCollectives, outputHeadQuantization, lighter);
    }

    @Override
    public PlannedTensorRef forward(PlannedTensorRef embedding, int startPos, KvCacheSession pastKeyValues,
                                    Optional<Consumer<List<TensorRef>>> tensorReducer, ForwardPhase phase,
                                    int batchSize, int sequenceLength, int[] attentionMask, ForwardContext ignored) {
        Spark2_5Config sparkConfig = (Spark2_5Config) config;
        try (Spark2_5RopeCache cache = Spark2_5RopeCache.create(sparkConfig, startPos, sequenceLength, lighter)) {
            Spark2_5ForwardContext context = new Spark2_5ForwardContext(cache,
                    positions(startPos, sequenceLength), attentionMask);
            return super.forward(embedding, startPos, pastKeyValues, tensorReducer, phase,
                    batchSize, sequenceLength, attentionMask, context);
        }
    }

    @Override
    public EmbedInput loadInputWeights() {
        embedTokenWeightsRef = registerModelTensorRef(weights.loadRef("model.embedding.weight"));

        return new EmbedInput(this) {
            @Override
            public TensorRef inputTokenToEmbedding(int inputToken, int unusedPosition) {
                long start = System.currentTimeMillis();
                try (TensorRef row = embedTokenWeightsRef.slice(inputToken)) {
                    TensorRef embedding = makeDenseTensorRef(1, config.embeddingLength);
                    //System.out.println("embed " + embedding.dType());
                    //System.out.println("row " + row.dType());
                    if (row.dType() == embedding.dType()) {
                        lighter.copy(row, 0, embedding, 0, config.embeddingLength);
                        //System.out.println("same");
                    } else {
                        //System.out.println("reshape");
                        lighter.reshape(row, embedding);
                    }
                    //System.out.println("token " + inputToken + tokenizer.idToToken(inputToken).get());
                    //System.out.println("embed " + (System.currentTimeMillis()- start));
                    //System.out.println(embedding.shape() );
                    return embedding;
                }
            }
        };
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
                Response response = model.generate(UUID.randomUUID(), prompt, new GeneratorParameters()
                                .withMaxTokens(20)
                                .withTemperature(0.0f),
                        (x,y)-> {System.out.println(System.currentTimeMillis() + "x: "+x + " y:"+ y ); });
                System.out.println(response);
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
                /*
                return new Spark2_5Model(inferenceType, config, weightLoader, tokenizer, workingMem,
                        workingQuant, effectiveModelQType, mr, settings, toolCallParser, pool, tensorParallelContext,
                        tensorParallelCollectives, outputHeadQuantization, lighter);*/
                return new MyModel(inferenceType, config, weightLoader, tokenizer, workingMem,
                        workingQuant, effectiveModelQType, mr, settings, toolCallParser, pool, tensorParallelContext,
                        tensorParallelCollectives, outputHeadQuantization, lighter);
            }
        };
        return builder;
    }
}
