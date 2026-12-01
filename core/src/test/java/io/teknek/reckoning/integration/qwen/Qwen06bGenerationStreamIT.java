package io.teknek.reckoning.integration.qwen;

import static org.junit.jupiter.api.Assertions.assertFalse;

import io.teknek.reckoning.generator.GeneratedToken;
import io.teknek.reckoning.generator.GenerationStream;
import io.teknek.reckoning.generator.GeneratorParameters;
import io.teknek.reckoning.generator.Response;
import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.model.AutoModelForCausaLm;
import io.teknek.reckoning.safetensors.fetch.ModelFetcher;
import io.teknek.reckoning.safetensors.prompt.PromptContext;
import java.util.UUID;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

/** Manual smoke test for the side-by-side token stream API. */
class Qwen06bGenerationStreamIT {

    @Test
    void streamsCachedQwenTokens() {
        ModelFetcher fetcher = new ModelFetcher("edwardcapriolo", "Qwen3-0.6B-JQ4")
                .withDownload(false);
        Assumptions.assumeTrue(fetcher.pathForModel().toFile().isDirectory(),
                "Qwen3-0.6B-JQ4 cache is not present: " + fetcher.pathForModel());

        try (AbstractModel model = AutoModelForCausaLm.newBuilder(fetcher)
                .withDownload(false)
                .buildLocalTransformerModel();
             GenerationStream stream = model.generateStream(
                     UUID.randomUUID(),
                     model.promptSupport().orElseThrow().builder()
                             .addUserMessage("Explain why the sky is blue in one sentence.")
                             .build(),
                     new GeneratorParameters().withTemperature(0.0f).withMaxTokens(500))) {
            StringBuilder streamedText = new StringBuilder();
            for (GeneratedToken token : stream) {
                System.out.print(token.text());
                System.out.flush();
                streamedText.append(token.text());
            }
            System.out.println();

            Response response = stream.result();
            System.out.println("finish_reason=" + response.finishReason);
            System.out.println("response_text=" + response.responseText);
            assertFalse(streamedText.isEmpty());
        }
    }
}
