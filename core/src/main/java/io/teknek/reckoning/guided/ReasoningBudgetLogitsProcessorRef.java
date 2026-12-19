package io.teknek.reckoning.guided;

import io.teknek.reckoning.model.ResponseContext;
import io.teknek.reckoning.tensor2.TensorRef;

import java.util.ArrayList;
import java.util.List;

/** Forces the configured reasoning end token sequence once the reasoning budget is exhausted. */
final class ReasoningBudgetLogitsProcessorRef implements LogitsProcessorRef {
    private final int[] startTokens;
    private final int[] endTokens;
    private final int[] forcedEndTokens;
    private final int budget;
    private final List<Integer> startMatch = new ArrayList<>();
    private final List<Integer> endMatch = new ArrayList<>();
    private boolean reasoning;
    private boolean ended;
    private boolean forcing;
    private int reasoningTokens;
    private int forcedEndIndex;

    ReasoningBudgetLogitsProcessorRef(int[] startTokens, int[] endTokens, int budget) {
        this(startTokens, endTokens, new int[0], budget, false);
    }

    ReasoningBudgetLogitsProcessorRef(int[] startTokens, int[] endTokens, int[] endPrefixTokens, int budget) {
        this(startTokens, endTokens, endPrefixTokens, budget, false);
    }

    ReasoningBudgetLogitsProcessorRef(int[] startTokens, int[] endTokens, int[] endPrefixTokens,
            int budget, boolean startsInReasoning) {
        if (startTokens == null || startTokens.length == 0 || endTokens == null || endTokens.length == 0) {
            throw new IllegalArgumentException("reasoning boundary token sequences must not be empty");
        }
        if (endPrefixTokens == null) {
            throw new IllegalArgumentException("reasoning end prefix tokens must not be null");
        }
        if (budget < 0) {
            throw new IllegalArgumentException("reasoning budget must be >= 0");
        }
        this.startTokens = startTokens.clone();
        this.endTokens = endTokens.clone();
        this.forcedEndTokens = new int[endPrefixTokens.length + endTokens.length];
        System.arraycopy(endPrefixTokens, 0, forcedEndTokens, 0, endPrefixTokens.length);
        System.arraycopy(endTokens, 0, forcedEndTokens, endPrefixTokens.length, endTokens.length);
        this.budget = budget;
        this.reasoning = startsInReasoning;
    }

    @Override
    public void process(TensorRef logits, ResponseContext responseContext) {
        if (!reasoning || ended) {
            return;
        }
        if (forcing || reasoningTokens >= budget) {
            forcing = true;
            int expected = forcedEndTokens[forcedEndIndex];
            for (int token = 0; token < logits.shape().last(); token++) {
                if (token != expected) {
                    logits.set(Float.NEGATIVE_INFINITY, 0, token);
                }
            }
        }
    }

    @Override
    public void accept(int tokenId, ResponseContext responseContext) {
        if (ended) {
            return;
        }
        if (!reasoning) {
            if (matchesPrefix(startMatch, startTokens, tokenId)) {
                reasoning = true;
                reasoningTokens = 0;
                startMatch.clear();
            }
            return;
        }
        if (forcing) {
            if (tokenId != forcedEndTokens[forcedEndIndex]) {
                throw new IllegalStateException("reasoning end token sequence was not followed");
            }
            forcedEndIndex++;
            if (forcedEndIndex == forcedEndTokens.length) {
                ended = true;
            }
            return;
        }
        if (matchesPrefix(endMatch, endTokens, tokenId)) {
            if (endMatch.size() == endTokens.length) {
                ended = true;
                endMatch.clear();
            }
            return;
        }
        reasoningTokens++;
    }

    private static boolean matchesPrefix(List<Integer> match, int[] target, int tokenId) {
        int expected = match.size();
        if (tokenId == target[expected]) {
            match.add(tokenId);
            return true;
        }
        match.clear();
        if (tokenId == target[0]) {
            match.add(tokenId);
        }
        return false;
    }
}
