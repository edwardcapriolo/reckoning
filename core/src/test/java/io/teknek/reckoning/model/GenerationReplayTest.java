package io.teknek.reckoning.model;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import io.teknek.reckoning.generator.FinishReason;
import io.teknek.reckoning.generator.GeneratedToken;
import io.teknek.reckoning.generator.GeneratorParameters;
import io.teknek.reckoning.generator.Response;
import io.teknek.reckoning.toolcallparser.ToolCallParser;
import java.util.List;
import java.util.Optional;
import java.util.Set;
import org.junit.jupiter.api.Test;

class GenerationReplayTest {

    @Test
    void replaysTokensWithoutRunningInference() {
        AbstractModel model = mock(AbstractModel.class);
        ToolCallParser parser = mock(ToolCallParser.class);
        when(model.isSpecialToken(any(Integer.class))).thenReturn(false);
        when(model.getToolCallParser()).thenReturn(parser);
        when(parser.shouldEndTurn(any(ResponseContext.class), any(Integer.class)))
                .thenReturn(Optional.empty());
        when(model.stopWords(any(GeneratorParameters.class), any(ResponseContext.class), any(Integer.class)))
                .thenReturn(Optional.empty());
        when(model.postProcessResponse(any(Response.class)))
                .thenAnswer(invocation -> invocation.getArgument(0));

        Response response = GenerationReplay.replay(
                model,
                0,
                List.of(
                        new GeneratedToken(10, "one"),
                        new GeneratedToken(11, " two"),
                        new GeneratedToken(12, " three")),
                new GeneratorParameters().withMaxTokens(3));

        assertEquals(FinishReason.MAX_TOKENS, response.finishReason);
        assertEquals("one two three", response.responseText);
    }

    @Test
    void thinkingCutOffByMaxTokens() {
        AbstractModel model = mock(AbstractModel.class);
        ToolCallParser parser = mock(ToolCallParser.class);
        when(model.isSpecialToken(any(Integer.class))).thenReturn(false);
        when(model.getToolCallParser()).thenReturn(parser);
        when(parser.shouldEndTurn(any(ResponseContext.class), any(Integer.class)))
                .thenReturn(Optional.empty());
        when(model.stopWords(any(GeneratorParameters.class), any(ResponseContext.class), any(Integer.class)))
                .thenReturn(Optional.empty());
        when(model.postProcessResponse(any(Response.class)))
                .thenAnswer(invocation -> invocation.getArgument(0));

        Response response = GenerationReplay.replay(
                model,
                0,
                List.of(
                        new GeneratedToken(20, "<think>"),
                        new GeneratedToken(21, "The sky is blue because"),
                        new GeneratedToken(22, " of atmospheric scattering.")),
                new GeneratorParameters().withMaxTokens(3));

        assertEquals(FinishReason.MAX_TOKENS, response.finishReason);
        assertEquals("", response.responseText);
        assertEquals("The sky is blue because of atmospheric scattering.", response.reasoning);
    }

    @Test
    void thinkingWithStopTokenCompletion() {
        AbstractModel model = mock(AbstractModel.class);
        ToolCallParser parser = mock(ToolCallParser.class);
        when(model.isSpecialToken(99)).thenReturn(true);
        when(model.isSpecialToken(any(Integer.class))).thenReturn(false);
        when(model.isSpecialToken(99)).thenReturn(true);
        when(model.getToolCallParser()).thenReturn(parser);
        when(parser.shouldEndTurn(any(ResponseContext.class), any(Integer.class)))
                .thenReturn(Optional.empty());
        when(model.stopWords(any(GeneratorParameters.class), any(ResponseContext.class), any(Integer.class)))
                .thenReturn(Optional.empty());
        when(model.postProcessResponse(any(Response.class)))
                .thenAnswer(invocation -> invocation.getArgument(0));

        Response response = GenerationReplay.replay(
                model,
                0,
                List.of(
                        new GeneratedToken(20, "<think>"),
                        new GeneratedToken(21, "The atmosphere scatters blue light."),
                        new GeneratedToken(22, "</think>"),
                        new GeneratedToken(23, "The sky is blue because blue light scatters more."),
                        new GeneratedToken(99, "<|im_end|>")),
                new GeneratorParameters(),
                Set.of(99));

        assertEquals(FinishReason.STOP_TOKEN, response.finishReason);
        assertEquals("The atmosphere scatters blue light.", response.reasoning);
        assertEquals("The sky is blue because blue light scatters more.<|im_end|>", response.responseText);
    }
}
