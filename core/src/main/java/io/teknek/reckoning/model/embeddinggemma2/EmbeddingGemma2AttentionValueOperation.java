package io.teknek.reckoning.model.embeddinggemma2;

import io.teknek.reckoning.tensor2.Lighter;
import io.teknek.reckoning.tensor2.TensorRef;
import io.teknek.reckoning.tensor2.BatchDotProduct;
import io.teknek.reckoning.tensor2.GemmKernel;
import io.teknek.reckoning.tensor2.Threading;
import io.teknek.reckoning.tensor2.Transpose;
import io.teknek.reckoning.tensor.TensorShape;

import java.util.Objects;

/** Aggregates value rows using per-head attention probabilities. */
public final class EmbeddingGemma2AttentionValueOperation {
    private static final int OUTPUT_TILE_SIZE = 64;
    private final int queryHeads;
    private final int keyValueHeads;
    private final int headWidth;

    /** Creates a value aggregation operation with grouped-query head mapping. */
    public EmbeddingGemma2AttentionValueOperation(int queryHeads, int keyValueHeads, int headWidth) {
        if (queryHeads <= 0 || keyValueHeads <= 0 || headWidth <= 0 || queryHeads % keyValueHeads != 0) {
            throw new IllegalArgumentException("Invalid EmbeddingGemma 2 attention value configuration");
        }
        this.queryHeads = queryHeads;
        this.keyValueHeads = keyValueHeads;
        this.headWidth = headWidth;
    }

    /** Computes {@code output = attentionProbabilities * values} for every query head. */
    public void apply(TensorRef[] scores, TensorRef values, TensorRef output, Lighter lighter) {
        Objects.requireNonNull(scores, "scores");
        Objects.requireNonNull(values, "values");
        Objects.requireNonNull(output, "output");
        Objects.requireNonNull(lighter, "lighter");
        if (scores.length != queryHeads || values.dims() != 2 || output.dims() != 2
                || values.shape().last() != keyValueHeads * headWidth
                || output.shape().last() != queryHeads * headWidth
                || output.shape().first() != values.shape().first()) {
            throw new IllegalArgumentException("Invalid EmbeddingGemma 2 attention value tensor shapes");
        }
        lighter.clear(output);
        try (TensorRef transposedValues = lighter.allocate(values.dType(),
                TensorShape.of(values.shape().last(), values.shape().first()))) {
            lighter.transpose(new Transpose(values).destination(transposedValues));
            for (int head = 0; head < queryHeads; head++) {
                applyHead(scores[head], transposedValues, output, head, lighter);
            }
        }
    }

    /** Aggregates one query head into its disjoint packed output range. */
    public void applyHead(TensorRef score, TensorRef transposedValues, TensorRef output, int head, Lighter lighter) {
        Objects.requireNonNull(score, "score");
        Objects.requireNonNull(transposedValues, "transposedValues");
        Objects.requireNonNull(output, "output");
        Objects.requireNonNull(lighter, "lighter");
        if (head < 0 || head >= queryHeads) {
            throw new IllegalArgumentException("Attention head is out of bounds");
        }
            if (score == null || score.dims() != 2 || score.shape().first() != output.shape().first()
                    || score.shape().last() != transposedValues.shape().last()) {
                throw new IllegalArgumentException("Attention score shape does not match values");
            }
            int valueHead = head / (queryHeads / keyValueHeads);
            int outputOffset = head * headWidth;
            int valueOffset = valueHead * headWidth;
            lighter.batchDotProduct(new BatchDotProduct()
                    .result(output)
                    .a(score)
                    .b(transposedValues)
                    .aColumnOffset(0)
                    .bColumnOffset(0)
                    .columnLength(score.shape().last())
                    .resultRowOffset(outputOffset - valueOffset)
                    .bRowOffset(valueOffset)
                    .rowChunkSize(headWidth)
                    .kernel(GemmKernel.TILED)
                    .threading(Threading.PROVIDER)
                    .tileSize(OUTPUT_TILE_SIZE));
    }
}
