package io.teknek.reckoning.grace;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import java.io.File;
import java.util.Map;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Exact token-ID fixture from the official Qwen4 tokenizer README. */

class Qwen4TokenizerTest {
    private static Qwen4Tokenizer tokenizer;
    private static File modelDirectory;

    @BeforeAll
    static void loadTokenizer() {
        modelDirectory = new TokenizerModelFetcher("Qwen", "Qwen4-35B-A3B").maybeDownload();
        tokenizer = Qwen4Tokenizer.fromPretrained(modelDirectory.toPath());
    }

    @Test
    void officialReadmeChatExampleProducesThePublishedTokenIds() {
        int[] actual = tokenizer.applyChatTemplate(
                List.of(Qwen4ChatEncoder.Message.user(
                        "Write a Python function to merge two sorted linked lists. <think>")),
                List.of(), true, null, "high", true);
        assertArrayEquals(new int[]{
                248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
                248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140,
                13, 361, 26003, 29, 248046, 198,
                248045, 74455, 198, 248068
        }, actual);
    }

    @Test
    void dataTextCannotInjectThinkControlButProtocolTextCan() {
        assertArrayEquals(new int[]{361, 26003, 29}, tokenizer.encodeSegment(" <think>", false));
        assertArrayEquals(new int[]{248068}, tokenizer.encodeSegment("<think>", true));
    }

    @Test
    void parsesReasoningAndToolCallIdsWithoutReencodingBodyText() {
        int[] ids = tokenizer.encodeSegment(
                "<think>reason</think>answer<tool_call>\n<function=search>\n"
                        + "<parameter=q>\n42\n</parameter>\n</function>\n</tool_call>", true);

        Qwen4Tokenizer.ParsedAssistantResponse parsed = tokenizer.parseAssistantResponseIds(ids);

        org.junit.jupiter.api.Assertions.assertEquals("reason", parsed.reasoningContent());
        org.junit.jupiter.api.Assertions.assertEquals("answer", parsed.content());
        org.junit.jupiter.api.Assertions.assertEquals("search", parsed.toolCalls().getFirst().name());
        org.junit.jupiter.api.Assertions.assertEquals(42, parsed.toolCalls().getFirst().arguments().get("q"));
    }

    @Test
    void exposesExpectedVocabularyAndControlTokenIds() {
        assertEquals(248320, tokenizer.vocabSize());
        assertEquals(248044, tokenizer.tokenToId("<|endoftext|>").orElseThrow());
        assertEquals(248045, tokenizer.tokenToId("<|im_start|>").orElseThrow());
        assertEquals(248046, tokenizer.tokenToId("<|im_end|>").orElseThrow());
        assertEquals(248068, tokenizer.tokenToId("<think>").orElseThrow());
        assertEquals(248069, tokenizer.tokenToId("</think>").orElseThrow());
    }

    @Test
    void metadataDispatchSelectsQwen4InsteadOfGenericTiktokenByFilePresence() {
        PreTrainedTokenizer selected = AutoTokenizer.fromPretrained(modelDirectory.toPath());
        assertTrue(selected instanceof Qwen4Tokenizer);

        TiktokenTokenizer generic = TiktokenTokenizer.fromPretrained(modelDirectory.toPath());
        assertFalse(generic instanceof Qwen4Tokenizer);
        assertArrayEquals(new int[]{24342}, generic.encodeSegment("Reason", false));
    }

    @Test
    void preservesUnicodeWhitespaceAndPunctuationThroughRawByteRoundTrip() {
        String text = "Hello, 世界!\n\tCafé 42";
        int[] ids = tokenizer.encodeSegment(text, false);

        assertEquals(text, tokenizer.decode(new TokenIds(ids), false, false, false, false));
        assertTrue(ids.length > 0);
    }

    @Test
    void rendersThinkingEffortInstructionsAndGenerationControl() {
        String high = tokenizer.chatEncoder().renderString(
                List.of(Qwen4ChatEncoder.Message.user("hello")), List.of(), true,
                null, "high", true);
        String off = tokenizer.chatEncoder().renderString(
                List.of(Qwen4ChatEncoder.Message.user("hello")), List.of(), true,
                false, null, true);

        assertTrue(high.startsWith("<|im_start|>system\nReasoning effort is set to high."));
        assertTrue(high.endsWith("<|im_start|>assistant\n<think>"));
        assertTrue(off.contains("Reasoning effort is set to off."));
        assertTrue(off.endsWith("<|im_start|>assistant\n<think></think>"));
    }

    @Test
    void rendersHistoricalAssistantThinkingBeforeAnswer() {
        String rendered = tokenizer.chatEncoder().renderString(
                List.of(Qwen4ChatEncoder.Message.user("question"),
                        new Qwen4ChatEncoder.Message("assistant", "answer", "reasoning", List.of(), null)),
                List.of(), false, null, "high", true);

        assertTrue(rendered.contains("<|im_start|>assistant\n<think>reasoning</think>answer<|im_end|>"));
    }

    @Test
    void rendersToolDefinitionsAndCalls() {
        String rendered = tokenizer.chatEncoder().renderString(
                List.of(Qwen4ChatEncoder.Message.user("use a tool")),
                List.of(Map.of("type", "function", "function", Map.of(
                        "name", "search", "description", "Find a value"))),
                true, null, "high", true);

        assertTrue(rendered.contains("<tools>"));
        assertTrue(rendered.contains("\"name\":\"search\""));
        assertTrue(rendered.endsWith("<|im_start|>assistant\n<think>"));
    }

    @Test
    void rendersAssistantToolCallParametersInOrder() {
        String rendered = tokenizer.chatEncoder().renderString(
                List.of(new Qwen4ChatEncoder.Message("assistant", "", null,
                        List.of(new Qwen4ChatEncoder.ToolCall("search",
                                Map.of("query", "q", "limit", 2))), null)),
                List.of(), false, null, "high", true);

        assertTrue(rendered.contains("<tool_call>\n<function=search>\n"));
        assertTrue(rendered.contains("<parameter=query>\nq\n</parameter>"));
        assertTrue(rendered.contains("<parameter=limit>\n2\n</parameter>"));
    }

    @Test
    void rejectsConflictingThinkingControls() {
        assertThrows(IllegalArgumentException.class,
                () -> Qwen4ChatEncoder.normalizeThinkingControls(false, "high"));
        assertThrows(IllegalArgumentException.class,
                () -> Qwen4ChatEncoder.normalizeThinkingControls(true, "off"));
        assertEquals("off", Qwen4ChatEncoder.normalizeThinkingControls(false, null));
    }

    @Test
    void rejectsIncompleteThinkAndToolBlocks() {
        int[] incompleteThink = tokenizer.encodeSegment("<think>unfinished", true);
        int[] incompleteTool = tokenizer.encodeSegment("<tool_call>\n<function=x>\n", true);

        assertThrows(IllegalArgumentException.class,
                () -> tokenizer.parseAssistantResponseIds(incompleteThink));
        assertThrows(IllegalArgumentException.class,
                () -> tokenizer.parseAssistantResponseIds(incompleteTool));
    }

    @Test
    void dropsSpecialTokensOnlyWhenRequestedDuringDecode() {
        int[] ids = tokenizer.encodeSegment("<think>hello</think>", true);

        assertFalse(tokenizer.decode(new TokenIds(ids), true, false, false, false).contains("<think>"));
        assertTrue(tokenizer.decode(new TokenIds(ids), false, false, false, false).contains("<think>"));
    }

    @Test
    void rendersMultimodalContentPartsWithProtocolTokens() {
        String rendered = tokenizer.chatEncoder().renderString(
                List.of(new Qwen4ChatEncoder.Message("user", List.of(
                        Qwen4ChatEncoder.ContentPart.image(),
                        Qwen4ChatEncoder.ContentPart.text("Describe this.")), null, List.of(), null)),
                List.of(), true, null, "high", true);

        assertTrue(rendered.contains("<|vision_start|><|image_pad|><|vision_end|>Describe this."));
    }

    @Test
    void reordersCompleteToolResultRunsByExplicitCallId() {
        String rendered = tokenizer.chatEncoder().renderString(
                List.of(
                        new Qwen4ChatEncoder.Message("assistant", "", null, List.of(
                                new Qwen4ChatEncoder.ToolCall("a", "first", Map.of()),
                                new Qwen4ChatEncoder.ToolCall("b", "second", Map.of())), null),
                        new Qwen4ChatEncoder.Message("tool", "result-b", null, List.of(), "b"),
                        new Qwen4ChatEncoder.Message("tool", "result-a", null, List.of(), "a")),
                List.of(), false, null, "high", true);

        assertTrue(rendered.indexOf("result-a") < rendered.indexOf("result-b"));
    }

    @Test
    void preserveThinkingRemovesOnlyEarlierAssistantReasoning() {
        String rendered = tokenizer.chatEncoder().renderString(
                List.of(
                        new Qwen4ChatEncoder.Message("user", "old", null, List.of(), null),
                        new Qwen4ChatEncoder.Message("assistant", "old answer", "old reasoning", List.of(), null),
                        new Qwen4ChatEncoder.Message("user", "new", null, List.of(), null),
                        new Qwen4ChatEncoder.Message("assistant", "new answer", "new reasoning", List.of(), null)),
                List.of(), false, null, "high", false);

        assertFalse(rendered.contains("old reasoning"));
        assertTrue(rendered.contains("new reasoning"));
    }
}
