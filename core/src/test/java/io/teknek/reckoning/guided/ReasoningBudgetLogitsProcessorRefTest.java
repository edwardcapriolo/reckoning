package io.teknek.reckoning.guided;

import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor.TensorShape;
import io.teknek.reckoning.tensor2.Lighter;
import io.teknek.reckoning.tensor2.TensorRef;
import io.teknek.reckoning.grace.AutoTokenizer;
import io.teknek.reckoning.grace.EncodeOptions;
import io.teknek.reckoning.grace.PreTrainedTokenizer;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Path;

class ReasoningBudgetLogitsProcessorRefTest {
    private static final int THINK_START_TOKEN_ID = 10;
    private static final int THINK_END_TOKEN_ID_PART_1 = 20;
    private static final int THINK_END_TOKEN_ID_PART_2 = 21;
    private static final int REASONING_TOKEN_ID_1 = 30;
    private static final int REASONING_TOKEN_ID_2 = 31;
    @Test
    void forcesEndSequenceAtBudgetAndResumesAfterIt() {
        ReasoningBudgetLogitsProcessorRef processor = new ReasoningBudgetLogitsProcessorRef(
                new int[]{THINK_START_TOKEN_ID},
                new int[]{THINK_END_TOKEN_ID_PART_1, THINK_END_TOKEN_ID_PART_2}, 2);
        Lighter lighter = new Lighter();
        try (TensorRef logits = logits(lighter)) {
            processor.accept(THINK_START_TOKEN_ID, null);
            processor.accept(REASONING_TOKEN_ID_1, null);
            processor.accept(REASONING_TOKEN_ID_2, null);
            processor.process(logits, null);

            assertOnlyTokenRemains(logits, THINK_END_TOKEN_ID_PART_1);

            processor.accept(THINK_END_TOKEN_ID_PART_1, null);
            clear(logits);
            processor.process(logits, null);
            assertOnlyTokenRemains(logits, THINK_END_TOKEN_ID_PART_2);

            processor.accept(THINK_END_TOKEN_ID_PART_2, null);
            clear(logits);
            processor.process(logits, null);
            assertAllTokensRemain(logits);
        }
    }

    @Test
    void naturalEndBeforeBudgetAvoidsForcing() {
        ReasoningBudgetLogitsProcessorRef processor = new ReasoningBudgetLogitsProcessorRef(
                new int[]{THINK_START_TOKEN_ID}, new int[]{THINK_END_TOKEN_ID_PART_1}, 3);
        Lighter lighter = new Lighter();
        try (TensorRef logits = logits(lighter)) {
            processor.accept(THINK_START_TOKEN_ID, null);
            processor.accept(REASONING_TOKEN_ID_1, null);
            processor.accept(THINK_END_TOKEN_ID_PART_1, null);
            processor.process(logits, null);

            assertAllTokensRemain(logits);
        }
    }

    @Test
    void forcesRealQwenTokenizationOfEndPrefixBeforeEndMarker() throws Exception {
        Path tokenizerPath = Path.of(getClass().getResource("/qwen2_model_dir").toURI());
        PreTrainedTokenizer tokenizer = AutoTokenizer.fromPretrained(tokenizerPath);
        int[] prefixTokens = tokenizer.encode(
                "This is my final result. Now I will generate the answer.",
                EncodeOptions.defaults().withoutSpecialTokens()).inputIds();
        assertTrue(prefixTokens.length > 1, "prefix should exercise multi-token forcing");

        int[] endTokens = {THINK_END_TOKEN_ID_PART_1};
        ReasoningBudgetLogitsProcessorRef processor = new ReasoningBudgetLogitsProcessorRef(
                new int[]{THINK_START_TOKEN_ID}, endTokens, prefixTokens, 0);
        int vocabularySize = Math.max(64, max(prefixTokens) + 1);
        Lighter lighter = new Lighter();
        try (TensorRef logits = logits(lighter, vocabularySize)) {
            processor.accept(THINK_START_TOKEN_ID, null);
            for (int expected : concat(prefixTokens, endTokens)) {
                clear(logits);
                processor.process(logits, null);
                assertOnlyTokenRemains(logits, expected);
                processor.accept(expected, null);
            }
            clear(logits);
            processor.process(logits, null);
            assertAllTokensRemain(logits);
        }
    }

    @Test
    void outputBeforeStartIsNotConstrained() {
        ReasoningBudgetLogitsProcessorRef processor = new ReasoningBudgetLogitsProcessorRef(
                new int[]{THINK_START_TOKEN_ID}, new int[]{THINK_END_TOKEN_ID_PART_1}, 0);
        Lighter lighter = new Lighter();
        try (TensorRef logits = logits(lighter)) {
            processor.process(logits, null);
            assertAllTokensRemain(logits);
        }
    }

    @Test
    void rejectsInvalidConfiguration() {
        assertThrows(IllegalArgumentException.class,
                () -> new ReasoningBudgetLogitsProcessorRef(new int[0], new int[]{THINK_END_TOKEN_ID_PART_1}, 1));
        assertThrows(IllegalArgumentException.class,
                () -> new ReasoningBudgetLogitsProcessorRef(new int[]{THINK_START_TOKEN_ID},
                        new int[]{THINK_END_TOKEN_ID_PART_1}, -1));
    }

    private static TensorRef logits(Lighter lighter) {
        return logits(lighter, 64);
    }

    private static TensorRef logits(Lighter lighter, int vocabularySize) {
        TensorRef logits = lighter.allocate(DType.F32, TensorShape.of(1, vocabularySize));
        for (int token = 0; token < vocabularySize; token++) {
            logits.set(1.0f, 0, token);
        }
        return logits;
    }

    private static void clear(TensorRef logits) {
        for (int token = 0; token < logits.shape().last(); token++) {
            logits.set(1.0f, 0, token);
        }
    }

    private static void assertOnlyTokenRemains(TensorRef logits, int expected) {
        for (int token = 0; token < logits.shape().last(); token++) {
            assertEquals(token == expected ? 1.0f : Float.NEGATIVE_INFINITY,
                    logits.get(0, token), "unexpected logit for token " + token);
        }
    }

    private static void assertAllTokensRemain(TensorRef logits) {
        for (int token = 0; token < logits.shape().last(); token++) {
            assertEquals(1.0f, logits.get(0, token));
        }
    }

    private static int max(int[] values) {
        int max = 0;
        for (int value : values) {
            max = Math.max(max, value);
        }
        return max;
    }

    private static int[] concat(int[] first, int[] second) {
        int[] result = new int[first.length + second.length];
        System.arraycopy(first, 0, result, 0, first.length);
        System.arraycopy(second, 0, result, first.length, second.length);
        return result;
    }
}
