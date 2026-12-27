package io.teknek.reckoning.grace;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import io.teknek.reckoning.grace.models.TokenizerConfig;

import java.io.IOException;
import java.math.BigInteger;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.SortedMap;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Qwen4 chat-protocol tokenizer built on the generic raw-byte tiktoken tokenizer. */
public final class Qwen4Tokenizer extends TiktokenTokenizer {
    public static final String TOKENIZER_CLASS_NAME = "Qwen4Tokenizer";
    public static final String MODEL_TYPE = "qwen4_moe";
    public static final String TEXT_MODEL_TYPE = "qwen4_moe_text";
    private static final int BASE_VOCAB_SIZE = 248044;
    private static final int VOCAB_SIZE = 248320;
    private static final ObjectMapper JSON = new ObjectMapper();
    private static final Pattern TOOL_CALL = Pattern.compile(
            "\\r?\\n?<function=(.*?)>\\r?\\n(.*?)</function>\\r?\\n?", Pattern.DOTALL);
    private static final Pattern PARAMETER = Pattern.compile(
            "(?:^|\\r?\\n)<parameter=(.*?)>\\r?\\n(.*?)\\r?\\n</parameter>", Pattern.DOTALL);

    private Qwen4Tokenizer(TiktokenBpeModel model, Map<String, Integer> specialIds,
                           SortedMap<Integer, AddedToken> addedTokens, TokenizerConfig config) {
        super(model, specialIds, addedTokens, config);
        if (model.tokenBytes().size() != BASE_VOCAB_SIZE) {
            throw new IllegalArgumentException("Unexpected Qwen4 base vocabulary size: "
                    + model.tokenBytes().size());
        }
    }

    public static Qwen4Tokenizer fromPretrained(Path modelPath) {
        try {
            Map<String, Integer> specialIds = qwen4SpecialIds();
            SortedMap<Integer, AddedToken> addedTokens = new TreeMap<>();
            for (Map.Entry<String, Integer> entry : specialIds.entrySet()) {
                addedTokens.put(entry.getValue(), new AddedToken(entry.getKey(), false, false, false, true, false));
            }
            Map<String, String> specialMap = Map.of(
                    "eos_token", "<|im_end|>",
                    "pad_token", "<|endoftext|>");
            List<String> additional = new ArrayList<>(specialIds.keySet());
            additional.remove("<|endoftext|>");
            additional.remove("<|im_end|>");
            TokenizerConfig config = new TokenizerConfig(null, "Qwen4Tokenizer", false, false,
                    BigInteger.valueOf(1_048_576), PaddingSide.RIGHT, TruncationSide.RIGHT,
                    specialMap, additional, false, false);
            TiktokenBpeModel model = TiktokenBpeModel.load(modelPath.resolve(VOCAB_FILE_NAME),
                    new Qwen4TiktokenPreTokenizer());
            return new Qwen4Tokenizer(model, specialIds, addedTokens, config);
        } catch (IOException error) {
            throw new java.io.UncheckedIOException(error);
        }
    }

    public Qwen4ChatEncoder chatEncoder() {
        return new Qwen4ChatEncoder(this);
    }

    public int[] applyChatTemplate(List<Qwen4ChatEncoder.Message> messages,
                                   List<Map<String, Object>> tools,
                                   boolean addGenerationPrompt, Boolean enableThinking,
                                   String reasoningEffort, boolean preserveThinking) {
        return chatEncoder().renderTokens(messages, tools, addGenerationPrompt, enableThinking,
                reasoningEffort, preserveThinking);
    }

    public record ParsedAssistantResponse(String reasoningContent, String content,
                                          List<Qwen4ChatEncoder.ToolCall> toolCalls) {
        public ParsedAssistantResponse {
            toolCalls = List.copyOf(toolCalls);
        }
    }

    /** Parses an assistant body without requiring a ChatML header or re-encoding decoded text. */
    public ParsedAssistantResponse parseAssistantResponseIds(int[] tokenIds) {
        int end = firstIndex(tokenIds, specialId("<|im_end|>"), 0, tokenIds.length);
        int start = 0;
        String reasoning = null;
        if (end > 0 && tokenIds[0] == specialId("<think>")) {
            int close = firstIndex(tokenIds, specialId("</think>"), 1, end);
            if (close >= end) {
                throw new IllegalArgumentException("Incomplete Qwen4 think block");
            }
            reasoning = decodeRange(tokenIds, 1, close);
            start = close + 1;
        }

        List<Qwen4ChatEncoder.ToolCall> calls = new ArrayList<>();
        int firstTool = firstIndex(tokenIds, specialId("<tool_call>"), start, end);
        String content = decodeRange(tokenIds, start, firstTool);
        int cursor = firstTool;
        while (cursor < end) {
            int close = firstIndex(tokenIds, specialId("</tool_call>"), cursor + 1, end);
            if (close >= end) {
                throw new IllegalArgumentException("Incomplete Qwen4 tool-call block");
            }
            String body = decodeRange(tokenIds, cursor + 1, close);
            Matcher callMatcher = TOOL_CALL.matcher(body);
            if (!callMatcher.matches()) {
                throw new IllegalArgumentException("Invalid Qwen4 tool-call body");
            }
            Map<String, Object> arguments = new LinkedHashMap<>();
            Matcher parameterMatcher = PARAMETER.matcher(callMatcher.group(2));
            while (parameterMatcher.find()) {
                arguments.put(parameterMatcher.group(1), parseValue(parameterMatcher.group(2)));
            }
            calls.add(new Qwen4ChatEncoder.ToolCall(callMatcher.group(1), arguments));
            cursor = firstIndex(tokenIds, specialId("<tool_call>"), close + 1, end);
        }
        return new ParsedAssistantResponse(reasoning, content.isEmpty() ? null : content, calls);
    }

    @Override
    public Optional<String> chatTemplate() {
        return Optional.empty();
    }

    @Override
    public int vocabSize() {
        return VOCAB_SIZE;
    }

    private String decodeRange(int[] tokenIds, int start, int end) {
        if (start >= end) {
            return "";
        }
        return decode(new TokenIds(java.util.Arrays.copyOfRange(tokenIds, start, end)),
                false, false, false, false);
    }

    private static int firstIndex(int[] values, int needle, int from, int limit) {
        for (int index = from; index < limit; index++) {
            if (values[index] == needle) {
                return index;
            }
        }
        return limit;
    }

    private static Object parseValue(String value) {
        try {
            JsonNode node = JSON.readTree(value);
            return JSON.convertValue(node, Object.class);
        } catch (Exception ignored) {
            return value;
        }
    }

    private static Map<String, Integer> qwen4SpecialIds() {
        Map<String, Integer> result = new LinkedHashMap<>();
        result.put("<|endoftext|>", 248044);
        result.put("<|im_start|>", 248045);
        result.put("<|im_end|>", 248046);
        result.put("<|object_ref_start|>", 248047);
        result.put("<|object_ref_end|>", 248048);
        result.put("<|box_start|>", 248049);
        result.put("<|box_end|>", 248050);
        result.put("<|quad_start|>", 248051);
        result.put("<|quad_end|>", 248052);
        result.put("<|vision_start|>", 248053);
        result.put("<|vision_end|>", 248054);
        result.put("<|vision_pad|>", 248055);
        result.put("<|image_pad|>", 248056);
        result.put("<|video_pad|>", 248057);
        result.put("<tool_call>", 248058);
        result.put("</tool_call>", 248059);
        result.put("<|fim_prefix|>", 248060);
        result.put("<|fim_middle|>", 248061);
        result.put("<|fim_suffix|>", 248062);
        result.put("<|fim_pad|>", 248063);
        result.put("<|repo_name|>", 248064);
        result.put("<|file_sep|>", 248065);
        result.put("<tool_response>", 248066);
        result.put("</tool_response>", 248067);
        result.put("<think>", 248068);
        result.put("</think>", 248069);
        result.put("<|audio_start|>", 248070);
        result.put("<|audio_end|>", 248071);
        result.put("<tts_pad>", 248072);
        result.put("<tts_text_bos>", 248073);
        result.put("<tts_text_eod>", 248074);
        result.put("<tts_text_bos_single>", 248075);
        result.put("<|audio_pad|>", 248076);
        return result;
    }
}
