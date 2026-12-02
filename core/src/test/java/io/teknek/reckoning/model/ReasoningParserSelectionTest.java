package io.teknek.reckoning.model;

import static org.junit.jupiter.api.Assertions.assertEquals;

import io.teknek.reckoning.safetensors.Config;
import java.util.List;
import org.junit.jupiter.api.Test;

class ReasoningParserSelectionTest {

    @Test
    void selectsQwenReasoningFormat() {
        Config config = config(List.of("Qwen3ForCausalLM"));
        ReasoningParser.Parsed parsed = AbstractModel.reasoningParser(config)
                .parse("<think>private</think>visible", "visible");

        assertEquals("private", parsed.reasoning());
        assertEquals("visible", parsed.content());
    }

    @Test
    void selectsGemma4ReasoningFormat() {
        Config config = config(List.of("Gemma4ForCausalLM"));
        ReasoningParser.Parsed parsed = AbstractModel.reasoningParser(config)
                .parse("<|channel>thought\nprivate<channel|>visible", "visible");

        assertEquals("private", parsed.reasoning());
        assertEquals("visible", parsed.content());
    }

    @Test
    void usesIdentityForModelsWithoutKnownReasoningFormat() {
        Config config = config(List.of("LlamaForCausalLM"));
        ReasoningParser.Parsed parsed = AbstractModel.reasoningParser(config)
                .parse("raw", "fallback");

        assertEquals(null, parsed.reasoning());
        assertEquals("fallback", parsed.content());
    }

    private static Config config(List<String> architectures) {
        return new Config(128, 16, 16, 2, 2, 1, 1.0e-5f, 64, 1, List.of(2),
                io.teknek.reckoning.math.ActivationFunction.Type.SILU, 10000.0,
                null, null, 8, null, null, null, null, null, null, architectures);
    }
}
