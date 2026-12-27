package io.teknek.reckoning.grace;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Qwen4's segment-based chat protocol, kept separate from the raw tiktoken BPE engine. */
public final class Qwen4ChatEncoder {
    public static final int IGNORE_INDEX = -100;
    private static final String IM_START = "<|im_start|>";
    private static final String IM_END = "<|im_end|>";
    private static final String THINK_OPEN = "<think>";
    private static final String THINK_CLOSE = "</think>";
    private static final String TOOL_OPEN = "<tool_call>";
    private static final String TOOL_CLOSE = "</tool_call>";
    private static final ObjectMapper JSON = new ObjectMapper();

    private final Qwen4Tokenizer tokenizer;

    public Qwen4ChatEncoder(Qwen4Tokenizer tokenizer) {
        this.tokenizer = tokenizer;
    }

    public record Message(String role, Object content, Object reasoningContent,
                          List<ToolCall> toolCalls, String toolCallId) {
        public Message {
            toolCalls = toolCalls == null ? List.of() : List.copyOf(toolCalls);
        }

        public static Message system(String content) {
            return new Message("system", content, null, List.of(), null);
        }

        public static Message user(String content) {
            return new Message("user", content, null, List.of(), null);
        }

        public static Message assistant(String content) {
            return new Message("assistant", content, null, List.of(), null);
        }
    }

    public record ToolCall(String id, String name, Map<String, Object> arguments) {
        public ToolCall {
            arguments = arguments == null ? Map.of() : Collections.unmodifiableMap(new LinkedHashMap<>(arguments));
        }

        public ToolCall(String name, Map<String, Object> arguments) {
            this(null, name, arguments);
        }

    }

    public record ContentPart(String type, String text) {
        public static ContentPart text(String value) {
            return new ContentPart("text", value);
        }

        public static ContentPart image() {
            return new ContentPart("image", null);
        }

        public static ContentPart video() {
            return new ContentPart("video", null);
        }

        public static ContentPart audio() {
            return new ContentPart("audio", null);
        }
    }

    public record Segment(String text, boolean allowSpecial, boolean trainable, String tag) {
    }

    public List<Segment> encode(List<Message> messages, List<Map<String, Object>> tools,
                                boolean addGenerationPrompt, Boolean enableThinking,
                                String reasoningEffort, boolean preserveThinking) {
        String effort = normalizeThinkingControls(enableThinking, reasoningEffort);
        List<Message> normalized = normalizeMessages(messages, preserveThinking);
        List<Segment> result = new ArrayList<>();

        addSpecial(result, IM_START + "system\n", "system/role");
        addData(result, "Reasoning effort is set to " + effort + ".", "system/prose");
        if (tools != null && !tools.isEmpty()) {
            addTools(result, tools);
        }
        addSpecial(result, IM_END + "\n", "system/end");

        for (Message message : normalized) {
            switch (message.role()) {
                case "system" -> renderSystem(result, message);
                case "user" -> renderUser(result, message);
                case "assistant" -> renderAssistant(result, message, "off".equals(effort));
                case "tool" -> renderTool(result, message);
                default -> throw new IllegalArgumentException("Unsupported Qwen4 role: " + message.role());
            }
        }

        if (addGenerationPrompt) {
            addSpecial(result, IM_START + "assistant\n" + THINK_OPEN, "generation");
            if ("off".equals(effort)) {
                addSpecial(result, THINK_CLOSE, "generation");
            }
        }
        return List.copyOf(result);
    }

    public int[] renderTokens(List<Message> messages, List<Map<String, Object>> tools,
                              boolean addGenerationPrompt, Boolean enableThinking,
                              String reasoningEffort, boolean preserveThinking) {
        List<Integer> ids = new ArrayList<>();
        for (Segment segment : encode(messages, tools, addGenerationPrompt, enableThinking,
                reasoningEffort, preserveThinking)) {
            for (int id : tokenizer.encodeSegment(segment.text(), segment.allowSpecial())) {
                ids.add(id);
            }
        }
        return ids.stream().mapToInt(Integer::intValue).toArray();
    }

    public String renderString(List<Message> messages, List<Map<String, Object>> tools,
                               boolean addGenerationPrompt, Boolean enableThinking,
                               String reasoningEffort, boolean preserveThinking) {
        StringBuilder result = new StringBuilder();
        for (Segment segment : encode(messages, tools, addGenerationPrompt, enableThinking,
                reasoningEffort, preserveThinking)) {
            result.append(segment.text());
        }
        return result.toString();
    }

    public static String normalizeThinkingControls(Boolean enableThinking, String reasoningEffort) {
        String effort = reasoningEffort == null
                ? (Boolean.FALSE.equals(enableThinking) ? "off" : "high")
                : reasoningEffort;
        if (!List.of("xhigh", "high", "low", "off").contains(effort)) {
            throw new IllegalArgumentException("Unsupported reasoning_effort: " + effort);
        }
        if (enableThinking != null) {
            if (!enableThinking && !"off".equals(effort)) {
                throw new IllegalArgumentException("enable_thinking=false conflicts with " + effort);
            }
            if (enableThinking && "off".equals(effort)) {
                throw new IllegalArgumentException("enable_thinking=true conflicts with off");
            }
        }
        return enableThinking != null && !enableThinking ? "off" : effort;
    }

    private List<Message> normalizeMessages(List<Message> messages, boolean preserveThinking) {
        List<Message> result = new ArrayList<>(messages.size());
        int lastUser = -1;
        for (int i = 0; i < messages.size(); i++) {
            Message message = messages.get(i);
            if ("user".equals(message.role())) {
                lastUser = i;
            }
        }
        for (int i = 0; i < messages.size(); i++) {
            Message message = messages.get(i);
            if (!preserveThinking && i < lastUser && "assistant".equals(message.role())) {
                result.add(new Message(message.role(), message.content(), null, message.toolCalls(), message.toolCallId()));
            } else {
                result.add(message);
            }
        }
        return reorderToolResults(result);
    }

    private List<Message> reorderToolResults(List<Message> messages) {
        List<Message> output = new ArrayList<>();
        Map<String, Integer> callOrder = Map.of();
        int index = 0;
        while (index < messages.size()) {
            Message message = messages.get(index);
            if ("assistant".equals(message.role())) {
                LinkedHashMap<String, Integer> order = new LinkedHashMap<>();
                for (int callIndex = 0; callIndex < message.toolCalls().size(); callIndex++) {
                    String id = message.toolCalls().get(callIndex).id();
                    if (id != null) {
                        order.putIfAbsent(id, callIndex);
                    }
                }
                callOrder = order;
                output.add(message);
                index++;
                continue;
            }
            if (!"tool".equals(message.role())) {
                output.add(message);
                index++;
                continue;
            }

            List<Message> run = new ArrayList<>();
            boolean complete = true;
            while (index < messages.size() && "tool".equals(messages.get(index).role())) {
                Message tool = messages.get(index++);
                if (tool.toolCallId() == null || !callOrder.containsKey(tool.toolCallId())) {
                    complete = false;
                }
                run.add(tool);
            }
            if (complete) {
                Map<String, Integer> orderForRun = callOrder;
                run.sort(java.util.Comparator.comparingInt(tool -> orderForRun.get(tool.toolCallId())));
            }
            output.addAll(run);
        }
        return output;
    }

    private void renderSystem(List<Segment> result, Message message) {
        addSpecial(result, IM_START + "system\n", "system/role");
        renderContent(result, message.content(), "system/content", false);
        addSpecial(result, IM_END + "\n", "system/end");
    }

    private void renderUser(List<Segment> result, Message message) {
        addSpecial(result, IM_START + "user\n", "user/role");
        renderContent(result, message.content(), "user/content", false);
        addSpecial(result, IM_END + "\n", "user/end");
    }

    private void renderAssistant(List<Segment> result, Message message, boolean thinkingOff) {
        addSpecial(result, IM_START + "assistant\n" + THINK_OPEN, "assistant/role");
        addData(result, reasoningText(message.reasoningContent()).trim(),
                "assistant/reasoning", true);
        addSpecial(result, THINK_CLOSE, "assistant/reasoning-end", !thinkingOff || message.reasoningContent() != null);
        renderContent(result, message.content(), "assistant/content", true);
        for (ToolCall toolCall : message.toolCalls()) {
            addSpecial(result, TOOL_OPEN + "\n", "tool-call/open", true);
            addData(result, "<function=" + toolCall.name() + ">\n" + renderArguments(toolCall.arguments())
                    + "</function>\n", "tool-call/body", true);
            addSpecial(result, TOOL_CLOSE, "tool-call/close", true);
        }
        addSpecial(result, IM_END, "assistant/end", true);
        addData(result, "\n", "assistant/newline");
    }

    private void renderTool(List<Segment> result, Message message) {
        addSpecial(result, IM_START + "tool\n", "tool/role");
        renderContent(result, message.content(), "tool/content", false);
        addSpecial(result, "\n" + IM_END + "\n", "tool/end");
    }

    private void addTools(List<Segment> result, List<Map<String, Object>> tools) {
        addSpecial(result, "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                + "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
                "tools/prose");
        for (Map<String, Object> tool : tools) {
            addData(result, json(tool) + "\n", "tools/schema");
        }
        addSpecial(result, "</tools>\n\nIf you choose to call a function, use exactly this format:\n", "tools/prose");
        addSpecial(result, TOOL_OPEN + "\n", "tools/example/open");
        addData(result, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
                + "</parameter>\n</function>\n", "tools/example/body");
        addSpecial(result, TOOL_CLOSE, "tools/example/close");
    }

    private void renderContent(List<Segment> result, Object content, String tag, boolean trainable) {
        if (content == null) {
            return;
        }
        if (content instanceof String text) {
            addData(result, text, tag, trainable);
            return;
        }
        if (content instanceof ContentPart part) {
            renderPart(result, part, tag, trainable);
            return;
        }
        if (content instanceof List<?> parts) {
            for (Object part : parts) {
                if (part instanceof ContentPart contentPart) {
                    renderPart(result, contentPart, tag, trainable);
                } else if (part instanceof String text) {
                    addData(result, text, tag, trainable);
                } else {
                    throw new IllegalArgumentException("Unsupported Qwen4 content part: " + part);
                }
            }
            return;
        }
        throw new IllegalArgumentException("Unsupported Qwen4 message content: " + content.getClass());
    }

    private void renderPart(List<Segment> result, ContentPart part, String tag, boolean trainable) {
        switch (part.type()) {
            case "text" -> addData(result, part.text(), tag, trainable);
            case "image" -> addSpecial(result, "<|vision_start|><|image_pad|><|vision_end|>", tag + "/image", trainable);
            case "video" -> addSpecial(result, "<|vision_start|><|video_pad|><|vision_end|>", tag + "/video", trainable);
            case "audio" -> addSpecial(result, "<|audio_start|><|audio_pad|><|audio_end|>", tag + "/audio", trainable);
            default -> throw new IllegalArgumentException("Unsupported Qwen4 content type: " + part.type());
        }
    }

    private static String reasoningText(Object reasoning) {
        if (reasoning == null) {
            return "";
        }
        if (reasoning instanceof String text) {
            return text;
        }
        if (reasoning instanceof List<?> parts) {
            StringBuilder result = new StringBuilder();
            for (Object part : parts) {
                if (part instanceof String text) {
                    result.append(text);
                } else if (part instanceof ContentPart contentPart && "text".equals(contentPart.type())) {
                    result.append(contentPart.text());
                } else {
                    result.append(json(part));
                }
            }
            return result.toString();
        }
        return json(reasoning);
    }

    private static String renderArguments(Map<String, Object> arguments) {
        StringBuilder result = new StringBuilder();
        for (Map.Entry<String, Object> entry : arguments.entrySet()) {
            result.append("<parameter=").append(entry.getKey()).append(">\n")
                    .append(valueText(entry.getValue())).append("\n</parameter>\n");
        }
        return result.toString();
    }

    private static String valueText(Object value) {
        return value instanceof String string ? string : json(value);
    }

    private static String json(Object value) {
        try {
            return JSON.writeValueAsString(value);
        } catch (JsonProcessingException error) {
            throw new IllegalArgumentException("Cannot serialize Qwen4 chat value", error);
        }
    }

    private static void addSpecial(List<Segment> result, String text, String tag) {
        addSpecial(result, text, tag, false);
    }

    private static void addSpecial(List<Segment> result, String text, String tag, boolean trainable) {
        if (!text.isEmpty()) {
            result.add(new Segment(text, true, trainable, tag));
        }
    }

    private static void addData(List<Segment> result, String text, String tag) {
        addData(result, text, tag, false);
    }

    private static void addData(List<Segment> result, String text, String tag, boolean trainable) {
        if (text != null && !text.isEmpty()) {
            result.add(new Segment(text, false, trainable, tag));
        }
    }
}
