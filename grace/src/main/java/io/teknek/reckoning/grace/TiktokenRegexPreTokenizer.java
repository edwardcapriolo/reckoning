package io.teknek.reckoning.grace;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Generic regex-driven tiktoken pre-tokenizer. */
final class TiktokenRegexPreTokenizer implements TiktokenBpeModel.PatternPreTokenizer {
    static final String DEFAULT_PATTERN =
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
                    + "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+"
                    + "|\\p{N}"
                    + "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
                    + "|\\s*[\\r\\n]+"
                    + "|\\s+(?!\\S)"
                    + "|\\s+";
    private final Pattern pattern;

    TiktokenRegexPreTokenizer(String regex) {
        this.pattern = Pattern.compile(regex);
    }

    @Override
    public List<String> split(String text) {
        List<String> pieces = new ArrayList<>();
        Matcher matcher = pattern.matcher(text);
        int cursor = 0;
        while (matcher.find()) {
            if (matcher.start() > cursor) {
                pieces.add(text.substring(cursor, matcher.start()));
            }
            pieces.add(matcher.group());
            cursor = matcher.end();
        }
        if (cursor < text.length()) {
            pieces.add(text.substring(cursor));
        }
        return pieces;
    }
}
