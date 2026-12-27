package io.teknek.reckoning.grace;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** The Unicode pre-tokenization expression used by the official Qwen4 tiktoken encoder. */
final class Qwen4TiktokenPreTokenizer implements TiktokenBpeModel.PatternPreTokenizer {
    private static final Pattern PATTERN = Pattern.compile(TiktokenRegexPreTokenizer.DEFAULT_PATTERN);

    @Override
    public List<String> split(String text) {
        List<String> pieces = new ArrayList<>();
        Matcher matcher = PATTERN.matcher(text);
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
