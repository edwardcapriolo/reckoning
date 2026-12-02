package io.teknek.reckoning.integration.qwen;

import io.teknek.reckoning.JsonUtils;
import io.teknek.reckoning.generator.GeneratedToken;
import io.teknek.reckoning.generator.FinishReason;
import io.teknek.reckoning.generator.GenerationStream;
import io.teknek.reckoning.generator.GeneratorParameters;
import io.teknek.reckoning.generator.Response;
import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.model.AutoModelForCausaLm;
import io.teknek.reckoning.safetensors.fetch.ModelFetcher;
import io.teknek.reckoning.safetensors.prompt.Function;
import io.teknek.reckoning.safetensors.prompt.PromptContext;
import io.teknek.reckoning.safetensors.prompt.Tool;
import io.teknek.reckoning.safetensors.prompt.ToolCall;
import io.teknek.reckoning.toolcallparser.IncrementalToolCallParser;
import io.teknek.reckoning.toolcallparser.QwenToolCallParser;
import java.io.BufferedWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

@EnabledIfSystemProperty(named = "reckoning.it", matches = "true")
class Qwen4bToolFixtureIT {

    private static AbstractModel model;

    @BeforeAll
    static void loadCachedModel() {
        ModelFetcher fetcher = new ModelFetcher("Qwen", "Qwen3-4B-JQ4").withDownload(false);
        model = AutoModelForCausaLm.newBuilder(fetcher)
                .withDownload(false)
                .withToolCallParser(new QwenToolCallParser())
                .buildLocalTransformerModel();
    }

    @AfterAll
    static void closeModel() {
        if (model != null) {
            model.close();
        }
    }

    @Test
    void capturesQwenToolCallTokenFixture() throws Exception {
        Tool weather = Tool.from(Function.builder()
                .name("get_weather")
                .description("Get the current weather for a city")
                .addParameter("city", "string", "City name", true)
                .build());
        PromptContext prompt = model.promptSupport().orElseThrow().builder()
                .addTemplateArgs(Map.of("enable_thinking", false))
                .addToolItem(weather)
                .addUserMessage("You must call get_weather now. Find the weather in Paris and do not answer with prose.")
                .build();

        Path fixture = Path.of("target", "replay", "qwen4b-tool-call.jsonl");
        Files.createDirectories(fixture.getParent());
        try (BufferedWriter output = Files.newBufferedWriter(fixture);
             GenerationStream stream = model.generateStream(
                     UUID.randomUUID(), prompt,
                     new GeneratorParameters().withTemperature(0.0f).withMaxTokens(128))) {
            IncrementalToolCallParser parser = model.getToolCallParser().incremental();
            List<ToolCall> streamedToolCalls = new ArrayList<>();
            List<GeneratedToken> recordedTokens = new ArrayList<>();
            for (GeneratedToken token : stream) {
                recordedTokens.add(token);
                output.write(JsonUtils.om.writeValueAsString(Map.of(
                        "token", token.token(), "text", token.text())));
                output.newLine();
                output.flush();
                System.out.print(token.text());
                System.out.flush();
                if (parser != null) {
                    streamedToolCalls.addAll(parser.accept(token.text()));
                }
            }
            System.out.println();
            Response response = stream.result();
            System.out.println("fixture=" + fixture.toAbsolutePath());
            System.out.println("finish_reason=" + response.finishReason);
            System.out.println("response_text=" + response.responseText);
            System.out.println("response_text_with_special_tokens=" + response.responseTextWithSpecialTokens);
            System.out.println("response_tool_calls=" + response.toolCalls);
            System.out.println("streamed_tool_calls=" + streamedToolCalls);
            org.junit.jupiter.api.Assertions.assertEquals(1, response.toolCalls.size());
            org.junit.jupiter.api.Assertions.assertEquals(1, streamedToolCalls.size());
            org.junit.jupiter.api.Assertions.assertEquals("get_weather", response.toolCalls.get(0).getName());
            org.junit.jupiter.api.Assertions.assertEquals("get_weather", streamedToolCalls.get(0).getName());
            org.junit.jupiter.api.Assertions.assertEquals(
                    response.toolCalls.get(0).getParameters(), streamedToolCalls.get(0).getParameters());

            Response replayed = io.teknek.reckoning.model.GenerationReplay.replay(
                    model, response.promptTokens, recordedTokens,
                    new GeneratorParameters().withTemperature(0.0f).withMaxTokens(128));
            org.junit.jupiter.api.Assertions.assertEquals(FinishReason.TOOL_CALLS, replayed.finishReason);
            org.junit.jupiter.api.Assertions.assertEquals(
                    response.toolCalls.get(0).getParameters(), replayed.toolCalls.get(0).getParameters());
        }
    }

}
