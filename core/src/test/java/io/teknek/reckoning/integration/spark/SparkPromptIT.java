package io.teknek.reckoning.integration.spark;

import io.teknek.reckoning.generator.GeneratorParameters;
import io.teknek.reckoning.generator.Response;
import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.model.AutoModelForCausaLm;
import io.teknek.reckoning.model.DoNothingGenerateEvent;
import io.teknek.reckoning.model.InferenceProfiler;
import io.teknek.reckoning.model.RopeStorageMode;
import io.teknek.reckoning.safetensors.fetch.ModelFetcher;
import io.teknek.reckoning.safetensors.prompt.PromptContext;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

import java.util.UUID;

@Tag("large-model")
public class SparkPromptIT {

    @Test
    public void gemmaAlbanyFirstTokens() {
        AutoModelForCausaLm.Builder builder = AutoModelForCausaLm.newBuilder(
                new ModelFetcher("edwardcapriolo", "Spark-X2.6-1.7B-JQ4") );
        builder.withRopeStorageMode(RopeStorageMode.ON_DEMAND);
        //builder.withKvKeyDType(DType.I8);
        //builder.withKvValueDType(DType.I8);
        //builder.withOutputHeadQuantization(DType.Q4);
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
}
