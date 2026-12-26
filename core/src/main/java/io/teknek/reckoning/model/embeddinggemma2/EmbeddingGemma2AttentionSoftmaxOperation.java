package io.teknek.reckoning.model.embeddinggemma2;

import io.teknek.reckoning.DType;
import io.teknek.reckoning.tensor2.Lighter;
import io.teknek.reckoning.tensor2.Softmax;
import io.teknek.reckoning.tensor2.TensorRef;

import java.util.Objects;

/** Applies a numerically stable row-wise softmax to masked attention scores. */
public final class EmbeddingGemma2AttentionSoftmaxOperation {
    /** Mask sentinel written by the score operation. */
    private static final float MASKED_SCORE = -Float.MAX_VALUE;

    /** Applies softmax independently to every query row of every head. */
    public void apply(TensorRef[] scores, Lighter lighter) {
        Objects.requireNonNull(scores, "scores");
        Objects.requireNonNull(lighter, "lighter");
        if (scores.length == 0) {
            throw new IllegalArgumentException("At least one attention score head is required");
        }
        for (TensorRef score : scores) {
            Objects.requireNonNull(score, "score");
            if (score.dims() != 2) {
                throw new IllegalArgumentException("Attention scores must be rank 2");
            }
            boolean[] visibleRows = maskScores(score);
            try (TensorRef normalized = lighter.softmax(new Softmax(score).dim(-1).dtype(DType.F32))) {
                lighter.copyStorage(normalized, score);
            }
            for (int row = 0; row < visibleRows.length; row++) {
                if (!visibleRows[row]) {
                    for (int key = 0; key < score.shape().last(); key++) {
                        score.set(0.0f, row, key);
                    }
                }
            }
        }
    }

    /** Applies the attention mask and records rows that have at least one visible key. */
    private boolean[] maskScores(TensorRef score) {
        boolean[] visibleRows = new boolean[score.shape().first()];
        for (int row = 0; row < score.shape().first(); row++) {
            for (int key = 0; key < score.shape().last(); key++) {
                if (score.get(row, key) != MASKED_SCORE) {
                    visibleRows[row] = true;
                }
            }
        }
        return visibleRows;
    }
}
