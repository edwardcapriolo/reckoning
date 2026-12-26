package io.teknek.reckoning.examples;

import io.teknek.reckoning.generator.GeneratorParameters;
import io.teknek.reckoning.model.AutoModelForCausaLm;
import io.teknek.reckoning.model.CausalLanguageModel;
import io.teknek.reckoning.model.DoNothingGenerateEvent;
import io.teknek.reckoning.safetensors.fetch.ModelFetcher;
import io.teknek.reckoning.safetensors.prompt.PromptContext;

import java.util.UUID;

/** Minimal Java application embedding Reckoning for a user-help response. */
public final class EmbeddedInferenceExample {
    private EmbeddedInferenceExample() {
    }

    public static void main(String[] args) throws Exception {
        ModelFetcher fetch = new ModelFetcher("edwardcapriolo", "Qwen3-0.6B-JQ4");
        try (CausalLanguageModel model = AutoModelForCausaLm.fromPretrained(fetch)) {
            PromptContext prompt = model.promptSupport().orElseThrow()
                    .builder()
                    .addUserMessage("I was asked to submit a TSV file. What is TSV, and how do I create one?\n"
                            + "Explain it for a user who has never worked with tabular data.")
                    .build();
            var response = model.generate(UUID.randomUUID(), prompt,
                    new GeneratorParameters().withMaxTokens(200), new DoNothingGenerateEvent());
            System.out.println(response.responseText);
        }
    }
}
