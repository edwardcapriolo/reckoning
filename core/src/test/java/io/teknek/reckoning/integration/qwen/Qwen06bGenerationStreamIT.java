package io.teknek.reckoning.integration.qwen;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.assertEquals;

import io.teknek.reckoning.generator.GeneratedToken;
import io.teknek.reckoning.generator.GenerationStream;
import io.teknek.reckoning.generator.GeneratorParameters;
import io.teknek.reckoning.generator.Response;
import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.model.AutoModelForCausaLm;
import io.teknek.reckoning.tensor.operations.util.NativeLibraryManager;
import io.teknek.reckoning.safetensors.fetch.ModelFetcher;
import io.teknek.reckoning.safetensors.prompt.PromptContext;
import java.util.UUID;
import java.util.Map;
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

    @Test
    void forcesReasoningEndWhenBudgetIsExhausted() {
        try (AbstractModel model = cachedModel(Map.of());
             GenerationStream stream = model.generateStream(UUID.randomUUID(), prompt(model),
                     parameters(0, null))) {
            for (GeneratedToken ignored : stream) {
            }
            Response response = stream.result();
            assertTrue(response.responseTextWithSpecialTokens.contains("</think>"),
                    response.responseTextWithSpecialTokens);
        }
    }

    @Test
    void forcesReasoningEndPrefixBeforeEndMarkerWhenBudgetIsExhausted() {
        String prefix = "This is my final result. Now I will generate the answer.";
        try (AbstractModel model = cachedModel(Map.of());
             GenerationStream stream = model.generateStream(UUID.randomUUID(), prompt(model),
                     parameters(0, prefix))) {
            for (GeneratedToken ignored : stream) {
            }
            Response response = stream.result();
            assertTrue(response.responseTextWithSpecialTokens.contains(prefix),
                    response.responseTextWithSpecialTokens);
            assertTrue(response.responseTextWithSpecialTokens.contains(prefix + "</think>"),
                    response.responseTextWithSpecialTokens);
        }
    }

    @Test
    void budgetedRunMatchesUnbudgetedPrefixThenForcesEnd() {
        int budget = 32;
        try (AbstractModel model = cachedModel(Map.of());
             GenerationStream unbudgeted = model.generateStream(UUID.randomUUID(), prompt(model),
                     parameters(null, null));
             GenerationStream budgeted = model.generateStream(UUID.randomUUID(), prompt(model),
                     parameters(budget, null))) {
            Response unbudgetedResponse = consume(unbudgeted);
            Response budgetedResponse = consume(budgeted);

            assertTrue(unbudgetedResponse.generatedTokens.size() > budget,
                    "unbudgeted run did not produce enough reasoning tokens");
            assertTrue(budgetedResponse.generatedTokens.size() > budget,
                    "budgeted run did not continue into answer generation");
            assertEquals(unbudgetedResponse.generatedTokens.subList(0, budget),
                    budgetedResponse.generatedTokens.subList(0, budget),
                    "budget changed tokens before the boundary");
            assertTrue(budgetedResponse.responseTextWithSpecialTokens.contains("</think>"),
                    budgetedResponse.responseTextWithSpecialTokens);
            System.out.println("unbudgeted_prefix=" + unbudgetedResponse.responseTextWithSpecialTokens
                    .substring(0, Math.min(240, unbudgetedResponse.responseTextWithSpecialTokens.length())));
            System.out.println("budgeted_response=" + budgetedResponse.responseTextWithSpecialTokens);
        }
    }

    private static AbstractModel cachedModel(Map<String, Object> extraReasoningConfig) {
        Assumptions.assumeTrue(NativeLibraryManager.initialize(),
                "Qwen reasoning IT requires native Tensor2 support: " + NativeLibraryManager.reason());
        ModelFetcher fetcher = new ModelFetcher("edwardcapriolo", "Qwen3-0.6B-JQ4")
                .withDownload(false);
        Assumptions.assumeTrue(fetcher.pathForModel().toFile().isDirectory(),
                "Qwen3-0.6B-JQ4 cache is not present: " + fetcher.pathForModel());
        Map<String, Object> reasoningConfig = new java.util.HashMap<>(Map.of(
                "reasoning_start_str", "<think>",
                "reasoning_end_str", "</think>"));
        reasoningConfig.putAll(extraReasoningConfig);
        return AutoModelForCausaLm.newBuilder(fetcher)
                .withDownload(false)
                .withReasoningConfig(reasoningConfig)
                .buildLocalTransformerModel();
    }

    private static PromptContext prompt(AbstractModel model) {
        return model.promptSupport().orElseThrow().builder()
                .addUserMessage("Explain why the sky is blue in one sentence.")
                .build();
    }

    private static GeneratorParameters parameters(Integer budget, String prefix) {
        GeneratorParameters parameters = new GeneratorParameters()
                .withTemperature(0.0f)
                .withMaxTokens(500);
        if (budget != null) {
            parameters.withThinkingTokenBudget(budget);
        }
        if (prefix != null) {
            parameters.withReasoningEndStrPrefix(prefix);
        }
        return parameters;
    }

    private static Response consume(GenerationStream stream) {
        for (GeneratedToken ignored : stream) {
        }
        return stream.result();
    }
}
