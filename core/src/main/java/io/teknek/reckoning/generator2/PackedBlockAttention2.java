package io.teknek.reckoning.generator2;

import com.google.common.base.Preconditions;
import io.dropwizard.metrics5.MetricRegistry;
import io.dropwizard.metrics5.Timer;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.model.InferenceProfiler;
import io.teknek.reckoning.tensor.kv.KvReadView;
import io.teknek.reckoning.tensor2.BatchDotProduct;
import io.teknek.reckoning.tensor2.MaxReduction;
import io.teknek.reckoning.tensor2.MaxReductionResult;
import io.teknek.reckoning.tensor2.RowView;
import io.teknek.reckoning.tensor2.Scale;
import io.teknek.reckoning.tensor2.ScaledSoftMax;
import io.teknek.reckoning.tensor2.Softmax;
import io.teknek.reckoning.tensor2.TensorRef;

import java.util.Optional;

/** TensorRef port of {@code PackedBlockAttention}; keep control flow mechanically aligned. */
public final class PackedBlockAttention2 {
    public enum SoftmaxMode {
        SCALED_FUSED,
        PYTORCH_EAGER
    }

    private static final long MAX_CONCURRENT_SCORE_BYTES = 16L * 1024L * 1024L;
    private static final int MAX_SCORE_ELEMENTS_PER_HEAD_TASK = 128 * 1024;

    private final AbstractModel model;
    private final MetricRegistry metricRegistry;
    private final int layerIndex;
    private final SoftmaxMode softmaxMode;

    public PackedBlockAttention2(AbstractModel model, MetricRegistry metricRegistry) {
        this(model, metricRegistry, -1, SoftmaxMode.SCALED_FUSED);
    }

    public PackedBlockAttention2(AbstractModel model, MetricRegistry metricRegistry, int layerIndex) {
        this(model, metricRegistry, layerIndex, SoftmaxMode.SCALED_FUSED);
    }

    public PackedBlockAttention2(AbstractModel model, MetricRegistry metricRegistry, int layerIndex,
            SoftmaxMode softmaxMode) {
        this.model = java.util.Objects.requireNonNull(model, "model");
        this.metricRegistry = java.util.Objects.requireNonNull(metricRegistry, "metricRegistry");
        this.layerIndex = layerIndex;
        this.softmaxMode = java.util.Objects.requireNonNull(softmaxMode, "softmaxMode");
    }

    public void forward(TensorRef output, TensorRef query, TensorRef keys, TensorRef values,
            int prefixRows, int queryRows, int numberOfHeads, int numberOfKeyValueHeads, int headSize,
            float scale, Float softcap, boolean causalWithinBlock) {
        forward(output, query, keys, values, prefixRows, queryRows, numberOfHeads, numberOfKeyValueHeads,
                headSize, scale, softcap, causalWithinBlock, 0);
    }

    public void forward(TensorRef output, TensorRef query, TensorRef keys, TensorRef values,
            int prefixRows, int queryRows, int numberOfHeads, int numberOfKeyValueHeads, int headSize,
            float scale, Float softcap, boolean causalWithinBlock, int slidingWindow) {
        Preconditions.checkArgument(query.shape().first() == queryRows, "query rows mismatch");
        Preconditions.checkArgument(output.shape().first() == queryRows, "output rows mismatch");
        Preconditions.checkArgument(keys.shape().first() >= prefixRows + queryRows, "keys missing visible rows");
        Preconditions.checkArgument(values.shape().first() >= prefixRows + queryRows, "values missing visible rows");
        Preconditions.checkArgument(numberOfHeads % numberOfKeyValueHeads == 0, "GQA heads must divide evenly");
        int headGroupSize = numberOfHeads / numberOfKeyValueHeads;
        output.memorySegment().fill((byte) 0);
        try (Timer.Context ignored = InferenceProfiler.timer(metricRegistry,
                "packedblockattention2.score_value").time()) {
            int totalVisibleRows = prefixRows + queryRows;
            int queryBlockRows = queryBlockRows(queryRows, totalVisibleRows);
            int headSplits = headSplitCount(numberOfHeads, queryBlockRows, totalVisibleRows);
            model.runChunks("packedblockattention2.heads", 0, numberOfHeads, headSplits,
                    (headStart, headCount) -> {
                int headEnd = headStart + headCount;
                for (int head = headStart; head < headEnd; head++) {
                    int kvHead = head / headGroupSize;
                    int queryOffset = head * headSize;
                    int kvOffset = kvHead * headSize;
                    for (int queryRowStart = 0; queryRowStart < queryRows; queryRowStart += queryBlockRows) {
                        int blockRows = Math.min(queryBlockRows, queryRows - queryRowStart);
                        try (TensorRef scores = model.makeDenseTensorRef(blockRows, totalVisibleRows)) {
                            try (Timer.Context timer = InferenceProfiler.timer(metricRegistry,
                                    "packedblockattention2.score").time()) {
                            model.getLighter().batchDotProduct(new BatchDotProduct()
                                    .result(scores)
                                    .a(query)
                                    .b(keys)
                                    .aRowOffset(queryRowStart)
                                    .aColumnOffset(queryOffset)
                                    .bColumnOffset(kvOffset)
                                    .columnLength(headSize)
                                    .resultRowOffset(0)
                                    .bRowOffset(0)
                                    .rowChunkSize(totalVisibleRows));
                            }
                            for (int localRow = 0; localRow < blockRows; localRow++) {
                                int row = queryRowStart + localRow;
                                int visibleEnd = causalWithinBlock ? prefixRows + row + 1 : totalVisibleRows;
                                int windowStart = slidingWindow > 0
                                        ? Math.max(0, visibleEnd - slidingWindow) : 0;
                                int visibleRows = visibleEnd - windowStart;
                                try (TensorRef scoreRow = scores.slice(localRow);
                                     TensorRef outputRow = output.slice(row)) {
                                     if (prefixRows + row == totalVisibleRows - 1) {
                                         emitAttentionDebug("attention_scores", head, prefixRows + row, scoreRow);
                                     }
                                     if (softmaxMode == SoftmaxMode.PYTORCH_EAGER) {
                                         try (Timer.Context timer = InferenceProfiler.timer(metricRegistry,
                                                      "packedblockattention2.softmax").time();
                                              TensorRef probabilities = sourceOrderedSoftmax(scoreRow, query, scale,
                                                      softcap, windowStart, visibleRows)) {
                                             if (prefixRows + row == totalVisibleRows - 1) {
                                                 emitAttentionDebug("attention_probabilities", head,
                                                         prefixRows + row, probabilities);
                                             }
                                              try (Timer.Context valueTimer = InferenceProfiler.timer(metricRegistry,
                                                      "packedblockattention2.value_saxpy").time()) {
                                                 model.getLighter().saxpy(probabilities, values, outputRow,
                                                         kvOffset, queryOffset, headSize, 0, windowStart, visibleRows);
                                             }
                                         }
                                     } else {
                                         TensorRef scoreInput = quantizeScoresForSoftmax(scoreRow, query, keys);
                                         TensorRef softmaxScores = scoreInput == null ? scoreRow : scoreInput;
                                         try {
                                             try (Timer.Context timer = InferenceProfiler.timer(metricRegistry,
                                                     "packedblockattention2.softmax").time()) {
                                                 model.getCompositeOps().scaledSoftMax(new ScaledSoftMax(scale)
                                                         .target(softmaxScores)
                                                         .offsetAndLength(windowStart, visibleRows)
                                                         .softcap(softcap));
                                             }
                                             if (prefixRows + row == totalVisibleRows - 1) {
                                                 emitAttentionDebug("attention_probabilities", head,
                                                         prefixRows + row, softmaxScores);
                                             }
                                             TensorRef attentionWeights = null;
                                             try {
                                                 attentionWeights = quantizeAttentionWeights(softmaxScores, query, values);
                                                 TensorRef weights = attentionWeights == null ? softmaxScores : attentionWeights;
                                                 try (Timer.Context timer = InferenceProfiler.timer(metricRegistry,
                                                         "packedblockattention2.value_saxpy").time()) {
                                                     model.getLighter().saxpy(weights, values, outputRow,
                                                             kvOffset, queryOffset, headSize,
                                                             windowStart, windowStart, visibleRows);
                                                 }
                                             } finally {
                                                 if (attentionWeights != null) attentionWeights.close();
                                             }
                                         } finally {
                                             if (scoreInput != null) scoreInput.close();
                                         }
                                     }
                                }
                            }
                        }
                    }
                }
            });
        }
    }

    public void forward(TensorRef output, TensorRef query, KvReadView prefixView, TensorRef currentKeys,
            TensorRef currentValues, int prefixRows, int queryRows, int numberOfHeads, int numberOfKeyValueHeads,
            int headSize, float scale, Float softcap, boolean causalWithinBlock) {
        forward(output, query, prefixView, currentKeys, currentValues, prefixRows, queryRows, numberOfHeads,
                numberOfKeyValueHeads, headSize, scale, softcap, causalWithinBlock, 0);
    }

    public void forward(TensorRef output, TensorRef query, KvReadView prefixView, TensorRef currentKeys,
            TensorRef currentValues, int prefixRows, int queryRows, int numberOfHeads, int numberOfKeyValueHeads,
            int headSize, float scale, Float softcap, boolean causalWithinBlock, int slidingWindow) {
        Preconditions.checkArgument(query.shape().first() == queryRows, "query rows mismatch");
        Preconditions.checkArgument(output.shape().first() == queryRows, "output rows mismatch");
        Preconditions.checkArgument(prefixView.visibleTokens() == prefixRows, "prefix rows mismatch");
        Preconditions.checkArgument(currentKeys.shape().first() == queryRows, "current key rows mismatch");
        Preconditions.checkArgument(currentValues.shape().first() == queryRows, "current value rows mismatch");
        Preconditions.checkArgument(numberOfHeads % numberOfKeyValueHeads == 0, "GQA heads must divide evenly");
        int headGroupSize = numberOfHeads / numberOfKeyValueHeads;
        output.memorySegment().fill((byte) 0);
        try (Timer.Context ignored = InferenceProfiler.timer(metricRegistry,
                "packedblockattention2.score_value").time()) {
            for (int row = 0; row < queryRows; row++) {
                int visibleEnd = causalWithinBlock ? prefixRows + row + 1 : prefixRows + queryRows;
                int windowStart = slidingWindow > 0 ? Math.max(0, visibleEnd - slidingWindow) : 0;
                int prefixEnd = Math.min(prefixRows, visibleEnd);
                int prefixStart = Math.min(windowStart, prefixEnd);
                int visiblePrefixRows = prefixEnd - prefixStart;
                int currentStart = Math.max(0, windowStart - prefixRows);
                int visibleRows = visiblePrefixRows + visibleEnd - Math.max(prefixRows, windowStart);
                try (TensorRef queryRow = query.slice(row);
                     TensorRef outputRow = output.slice(row);
                     TensorRef scores = model.makeDenseTensorRef(1, visibleRows)) {
                    for (int head = 0; head < numberOfHeads; head++) {
                        int kvHead = head / headGroupSize;
                        int queryOffset = head * headSize;
                        int kvOffset = kvHead * headSize;
                        try (Timer.Context timer = InferenceProfiler.timer(metricRegistry,
                                "packedblockattention2.score").time()) {
                            scoreCachedRows(scores, queryRow, prefixView, currentKeys, prefixStart, visiblePrefixRows,
                                    currentStart, visibleRows, queryOffset, kvOffset, headSize);
                        }
                        if (softmaxMode == SoftmaxMode.PYTORCH_EAGER) {
                            try (Timer.Context timer = InferenceProfiler.timer(metricRegistry,
                                         "packedblockattention2.softmax").time();
                                 TensorRef probabilities = sourceOrderedSoftmax(scores, query, scale, softcap,
                                         0, visibleRows)) {
                                try (Timer.Context valueTimer = InferenceProfiler.timer(metricRegistry,
                                        "packedblockattention2.value_saxpy").time()) {
                                    accumulateCachedRows(probabilities, outputRow, prefixView, currentValues,
                                            prefixStart, visiblePrefixRows, currentStart,
                                            visibleRows, kvOffset, queryOffset, headSize);
                                }
                            }
                        } else {
                            TensorRef scoreInput = quantizeScoresForSoftmax(scores, query, currentKeys);
                            TensorRef softmaxScores = scoreInput == null ? scores : scoreInput;
                            try {
                                try (Timer.Context timer = InferenceProfiler.timer(metricRegistry,
                                        "packedblockattention2.softmax").time()) {
                                    model.getCompositeOps().scaledSoftMax(new ScaledSoftMax(scale)
                                            .target(softmaxScores)
                                            .offsetAndLength(0, visibleRows)
                                            .softcap(softcap));
                                }
                                TensorRef attentionWeights = null;
                                try {
                                    attentionWeights = quantizeAttentionWeights(softmaxScores, query, currentValues);
                                    try (Timer.Context timer = InferenceProfiler.timer(metricRegistry,
                                            "packedblockattention2.value_saxpy").time()) {
                                        accumulateCachedRows(attentionWeights == null ? softmaxScores : attentionWeights,
                                                outputRow, prefixView, currentValues, prefixStart, visiblePrefixRows,
                                                currentStart, visibleRows, kvOffset, queryOffset, headSize);
                                    }
                                } finally {
                                    if (attentionWeights != null) attentionWeights.close();
                                }
                            } finally {
                                if (scoreInput != null) scoreInput.close();
                            }
                        }
                    }
                }
            }
        }
    }

    public void decodePagedAttention(TensorRef output, TensorRef query, TensorRef[] keyPages, TensorRef[] valuePages,
            int visibleRows, int numberOfHeads, int numberOfKeyValueHeads, int headSize, float scale, Float softcap) {
        try (Timer.Context ignored = InferenceProfiler.timer(metricRegistry,
                "packedblockattention2.decode_paged_attention").time()) {
            model.getCompositeOps().decodePagedAttention(output, query, keyPages, valuePages, visibleRows,
                    numberOfHeads, numberOfKeyValueHeads, headSize, scale, softcap,
                    model.getPool().getUnderlying(), model.getPool().getCoreCount());
        }
    }

    private void decodePagedAttentionFallback(TensorRef output, TensorRef query, TensorRef[] keyPages, TensorRef[] valuePages,
            int visibleRows, int numberOfHeads, int numberOfKeyValueHeads, int headSize, float scale, Float softcap) {
        Preconditions.checkArgument(keyPages.length == valuePages.length, "key/value page count mismatch");
        Preconditions.checkArgument(query.shape().first() == 1, "decode query must have one row");
        Preconditions.checkArgument(output.shape().first() == 1, "decode output must have one row");
        Preconditions.checkArgument(numberOfHeads % numberOfKeyValueHeads == 0, "GQA heads must divide evenly");
        int headGroupSize = numberOfHeads / numberOfKeyValueHeads;
        output.memorySegment().fill((byte) 0);
        try (Timer.Context ignored = InferenceProfiler.timer(metricRegistry,
                "packedblockattention2.decode_paged_attention").time()) {
            model.runChunks("packedblockattention2.decode_heads", 0, numberOfHeads,
                    Math.max(1, Math.min(numberOfHeads, model.getPool().getCoreCount())),
                    (headStart, headCount) -> {
                int headEnd = headStart + headCount;
                for (int head = headStart; head < headEnd; head++) {
                    int kvHead = head / headGroupSize;
                    int queryOffset = head * headSize;
                    int kvOffset = kvHead * headSize;
                    try (TensorRef scores = model.makeDenseTensorRef(1, visibleRows)) {
                        int globalRow = 0;
                        for (int pageIndex = 0; pageIndex < keyPages.length; pageIndex++) {
                            if (globalRow >= visibleRows) {
                                break;
                            }
                            TensorRef keyPage = keyPages[pageIndex];
                            int rows = pageRows(keyPage, pageIndex, keyPages.length, globalRow, visibleRows);
                            if (rows <= 0) {
                                continue;
                            }
                            model.getLighter().batchDotProduct(new BatchDotProduct()
                                    .result(scores)
                                    .a(query)
                                    .b(keyPage)
                                    .aColumnOffset(queryOffset)
                                    .bColumnOffset(kvOffset)
                                    .columnLength(headSize)
                                    .resultRowOffset(globalRow)
                                    .bRowOffset(0)
                                    .rowChunkSize(rows));
                            globalRow += rows;
                        }
                        emitAttentionDebug("attention_scores", head, visibleRows - 1, scores);
                        model.getCompositeOps().scaledSoftMax(new ScaledSoftMax(scale)
                                .target(scores)
                                .offsetAndLength(0, visibleRows)
                                .softcap(softcap));
                        emitAttentionDebug("attention_probabilities", head, visibleRows - 1, scores);
                        globalRow = 0;
                        try (TensorRef outputRow = output.slice(0)) {
                            for (int pageIndex = 0; pageIndex < valuePages.length; pageIndex++) {
                                if (globalRow >= visibleRows) {
                                    break;
                                }
                                TensorRef valuePage = valuePages[pageIndex];
                                int rows = pageRows(valuePage, pageIndex, valuePages.length, globalRow, visibleRows);
                                if (rows <= 0) {
                                    continue;
                                }
                                model.getLighter().saxpy(scores, valuePage, outputRow, kvOffset, queryOffset,
                                        headSize, globalRow, 0, rows);
                                globalRow += rows;
                            }
                        }
                    }
                }
            });
        }
    }

    private int pageRows(TensorRef page, int pageIndex, int pageCount, int globalRow, int visibleRows) {
        if (pageIndex == pageCount - 1) {
            return Math.min(page.shape().first(), visibleRows - globalRow);
        }
        int prefixRows = visibleRows - 1;
        return Math.min(page.shape().first(), prefixRows - globalRow);
    }

    private void scoreRows(TensorRef scores, TensorRef queryRow, KvReadView prefixView, TensorRef currentKeys,
            int prefixRows, int visibleRows, int queryOffset, int kvOffset, int headSize) {
        for (int keyPosition = 0; keyPosition < visibleRows; keyPosition++) {
            try (TensorRef keyRow = keyPosition < prefixRows
                    ? prefixView.keyRowRef(keyPosition)
                    : currentKeys.slice(keyPosition - prefixRows)) {
                model.getLighter().dotProductRows(scores, queryRow, keyRow, queryOffset, kvOffset, headSize,
                        0, 1, keyPosition);
            }
        }
    }

    private void scoreCachedRows(TensorRef scores, TensorRef queryRow, KvReadView prefixView, TensorRef currentKeys,
            int prefixStart, int visiblePrefixRows, int currentStart, int visibleRows,
            int queryOffset, int kvOffset, int headSize) {
        for (int keyPosition = 0; keyPosition < visibleRows; keyPosition++) {
            try (TensorRef keyRow = keyPosition < visiblePrefixRows
                    ? prefixView.keyRowRef(prefixStart + keyPosition)
                    : currentKeys.slice(currentStart + keyPosition - visiblePrefixRows)) {
                model.getLighter().dotProductRows(scores, queryRow, keyRow, queryOffset, kvOffset, headSize,
                        0, 1, keyPosition);
            }
        }
    }

    private void accumulateRows(TensorRef scores, TensorRef outputRow, KvReadView prefixView,
            TensorRef currentValues, int prefixRows, int visibleRows, int kvOffset, int queryOffset, int headSize) {
        for (int valuePosition = 0; valuePosition < visibleRows; valuePosition++) {
            try (TensorRef valueRow = valuePosition < prefixRows
                    ? prefixView.valueRowRef(valuePosition)
                    : currentValues.slice(valuePosition - prefixRows)) {
                model.getLighter().saxpy(scores.get(0, valuePosition), valueRow, outputRow,
                        kvOffset, queryOffset, headSize);
            }
        }
    }

    private void accumulateCachedRows(TensorRef scores, TensorRef outputRow, KvReadView prefixView,
            TensorRef currentValues, int prefixStart, int visiblePrefixRows, int currentStart, int visibleRows,
            int kvOffset, int queryOffset, int headSize) {
        for (int valuePosition = 0; valuePosition < visibleRows; valuePosition++) {
            try (TensorRef valueRow = valuePosition < visiblePrefixRows
                    ? prefixView.valueRowRef(prefixStart + valuePosition)
                    : currentValues.slice(currentStart + valuePosition - visiblePrefixRows)) {
                model.getLighter().saxpy(scores.get(0, valuePosition), valueRow, outputRow,
                        kvOffset, queryOffset, headSize);
            }
        }
    }

    private void emitAttentionDebug(String stage, int head, int position, TensorRef tensor) {
        if (layerIndex >= 0) {
            model.emitLayerDebug(layerIndex, stage + ".head" + head + ".position" + position, tensor);
        }
    }

    private TensorRef sourceOrderedSoftmax(TensorRef rawScores, TensorRef query, float scale, Float softcap,
            int offset, int length) {
        Preconditions.checkArgument(softcap == null,
                "PyTorch eager Spark softmax path does not support a softcap");
        TensorRef lighterScores = model.getLighter().reshape(rawScores, query.dType());
        try (lighterScores;
             TensorRef scoreWindow = model.getLighter().view(new RowView().source(lighterScores)
                     .columnOffset(offset).columnLength(length))) {
            model.getLighter().scale(new Scale(scale).target(scoreWindow).offsetAndLength(0, length));
            try (MaxReductionResult maximum = model.getLighter().max(
                         new MaxReduction(scoreWindow).dim(-1).keepDim(true));
              TensorRef shiftedScores = model.getLighter().subtract(scoreWindow, maximum.values())) {
                TensorRef probabilitiesF32 = model.getLighter().softmax(
                        new Softmax(shiftedScores).dim(-1).dtype(DType.F32));
                if (query.dType() == DType.F32) {
                    return probabilitiesF32;
                }
                try (probabilitiesF32) {
                    return model.getLighter().reshape(probabilitiesF32, query.dType());
                }
            }
        }
    }

    /** Optional HF-parity conversion; intentionally isolated for A/B experiments. */
    private TensorRef quantizeScoresForSoftmax(TensorRef scores, TensorRef query, TensorRef keys) {
        if (query.dType() != DType.BF16 || keys.dType() != DType.BF16) return null;
        try (TensorRef bf16Scores = model.getLighter().reshape(scores, DType.BF16)) {
            return model.getLighter().reshape(bf16Scores, DType.F32);
        }
    }

    /** HF Spark casts F32 softmax probabilities back to BF16 before multiplying BF16 values. */
    private TensorRef quantizeAttentionWeights(TensorRef scores, TensorRef query, TensorRef values) {
        if (query.dType() != io.teknek.reckoning.DType.BF16 || values.dType() != io.teknek.reckoning.DType.BF16) {
            return null;
        }
        try (Timer.Context timer = InferenceProfiler.timer(metricRegistry,
                "packedblockattention2.probability_quantize").time()) {
            return model.getLighter().reshape(scores, io.teknek.reckoning.DType.BF16);
        }
    }

    private int queryBlockRows(int queryRows, int visibleRows) {
        return Math.max(1, Math.min(queryRows, Math.max(1, MAX_SCORE_ELEMENTS_PER_HEAD_TASK / visibleRows)));
    }

    private int headSplitCount(int numberOfHeads, int queryBlockRows, int visibleRows) {
        long scoreBytes = (long) queryBlockRows * visibleRows * Float.BYTES;
        if (scoreBytes <= 0) {
            return 1;
        }
        long memoryBound = Math.max(1L, MAX_CONCURRENT_SCORE_BYTES / scoreBytes);
        int poolBound = Math.max(1, model.getPool().getCoreCount());
        return (int) Math.max(1L, Math.min(Math.min(numberOfHeads, poolBound), memoryBound));
    }
}
