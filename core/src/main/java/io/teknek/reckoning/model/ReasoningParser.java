package io.teknek.reckoning.model;

/** Parses model output into visible content and hidden reasoning content. */
@FunctionalInterface
public interface ReasoningParser {

    Parsed parse(String responseWithSpecialTokens, String fallbackContent);

    default Incremental incremental(boolean startsInReasoning) {
        return chunk -> new Parsed(chunk, null);
    }

    @FunctionalInterface
    interface Incremental {
        Parsed accept(String chunk);
    }

    record Parsed(String content, String reasoning) {
    }

    static ReasoningParser identity() {
        return (raw, fallback) -> new Parsed(fallback == null ? raw : fallback, null);
    }
}
