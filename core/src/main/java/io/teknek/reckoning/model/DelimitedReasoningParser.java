package io.teknek.reckoning.model;

/** Incremental reasoning parser for a model's opening and closing reasoning markers. */
final class DelimitedReasoningParser implements ReasoningParser {
    private final String open;
    private final String close;

    DelimitedReasoningParser(String open, String close) {
        this.open = open;
        this.close = close;
    }

    @Override
    public Parsed parse(String raw, String fallback) {
        if (raw == null || raw.isEmpty()) return new Parsed(clean(fallback), null);
        int start = raw.indexOf(open);
        if (start < 0) return new Parsed(clean(fallback), null);
        int end = raw.indexOf(close, start + open.length());
        if (end < 0) return new Parsed(clean(fallback), null);
        String reasoning = raw.substring(start + open.length(), end).trim();
        String content = clean(raw.substring(0, start) + raw.substring(end + close.length()));
        return new Parsed(content.isEmpty() ? clean(fallback) : content, reasoning.isEmpty() ? null : reasoning);
    }

    @Override
    public Incremental incremental(boolean startsInReasoning) {
        return new IncrementalState(startsInReasoning);
    }

    private String clean(String value) {
        return value == null ? "" : value.replace(open, "").replace(close, "").trim();
    }

    private final class IncrementalState implements Incremental {
        private final StringBuilder pending = new StringBuilder();
        private boolean reasoning;

        private IncrementalState(boolean startsInReasoning) {
            reasoning = startsInReasoning;
        }

        @Override
        public Parsed accept(String chunk) {
            pending.append(chunk == null ? "" : chunk);
            StringBuilder visible = new StringBuilder();
            StringBuilder thoughts = new StringBuilder();
            while (!pending.isEmpty()) {
                if (reasoning) {
                    int end = pending.indexOf(close);
                    if (end < 0) {
                        thoughts.append(pending);
                        pending.setLength(0);
                        break;
                    }
                    thoughts.append(pending, 0, end);
                    pending.delete(0, end + close.length());
                    reasoning = false;
                } else {
                    int start = pending.indexOf(open);
                    if (start < 0) {
                        visible.append(pending);
                        pending.setLength(0);
                        break;
                    }
                    visible.append(pending, 0, start);
                    pending.delete(0, start + open.length());
                    reasoning = true;
                }
            }
            return new Parsed(visible.toString(), thoughts.toString());
        }
    }
}
