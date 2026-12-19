package io.teknek.reckoning.model;

import com.google.common.base.Preconditions;
import io.dropwizard.metrics5.Timer;
import io.teknek.reckoning.generator.FinishReason;
import io.teknek.reckoning.generator.GeneratedToken;
import io.teknek.reckoning.generator.GeneratorParameters;
import io.teknek.reckoning.generator.GenerationStream;
import io.teknek.reckoning.generator.Response;
import io.teknek.reckoning.guided.LogitsProcessorFactory;
import io.teknek.reckoning.guided.LogitsProcessorRef;
import io.teknek.reckoning.toolcallparser.IncrementalToolCallParser;
import io.teknek.reckoning.safetensors.prompt.PromptContext;
import io.teknek.reckoning.tensor.TensorShape;
import io.teknek.reckoning.tensor2.TensorRef;
import io.teknek.sketches.SketchesSettings;

import java.util.Arrays;
import java.util.Objects;
import java.util.Optional;
import java.util.Random;
import java.util.UUID;
import java.util.concurrent.CancellationException;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.TimeUnit;

/**
 * Sampling boundary used by a TensorRef generation loop.
 *
 * <p>Forward execution remains owned by {@link GenerationBackendRef}; this class deliberately accepts its returned
 * {@link TensorRef} directly and never creates an {@code AbstractTensor} view.</p>
 */
public class GenerationEngineRef {
    private static final ScheduledExecutorService STREAM_TIMEOUTS = Executors.newScheduledThreadPool(1, task -> {
        Thread thread = new Thread(task, "reckoning-generation-stream-timeout");
        thread.setDaemon(true);
        return thread;
    });
    private final SketchesSettings sketchesSettings;

    public GenerationEngineRef() {
        this(SketchesSettings.DEFAULT);
    }

    public GenerationEngineRef(SketchesSettings sketchesSettings) {
        this.sketchesSettings = Objects.requireNonNull(sketchesSettings, "sketchesSettings");
    }

    /**
     * Samples one native forward result when the caller has not prepared a logits processor.
     *
     * <p>This entry point creates the processor for the request and accepts either a single-row
     * output or a prefill output, selecting the final row when necessary. The generation loop
     * should use {@link #sampleWithProcessor(AbstractModel, GeneratorParameters, TensorRef, TensorRef,
     * TensorRef, ResponseContext, Random, Optional)} instead, because it creates the processor
     * once and reuses it for every token.</p>
     */
    /*
    public SamplerReturn sample(AbstractModel model, GeneratorParameters parameters, TensorRef output,
                                TensorRef logits, TensorRef argMaxScratch, ResponseContext responseContext, Random random) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(model.sampleOutputRef, "model TensorRef output weights");
        Optional<LogitsProcessorRef> processor = LogitsProcessorFactory.createRef(model, parameters, sketchesSettings);
        if (output.shape().first() > 1) {
            try (TensorRef lastRow = output.slice((int) output.shape().first() - 1)) {
                return model.createNextTokenRef(parameters, lastRow, logits, responseContext, random, processor,
                        argMaxScratch);
            }
        }
        return model.createNextTokenRef(parameters, output, logits, responseContext, random, processor, argMaxScratch);
    }
    */
    /**
     * Samples one already-prepared generation step.
     *
     * <p>The caller must provide the processor created for the whole generation request and must
     * pass a single-row output. Keep processor construction and batched-output row selection in
     * {@link #sample(AbstractModel, GeneratorParameters, TensorRef, TensorRef, TensorRef,
     * ResponseContext, Random)}. If sampling behavior changes, update this method as well as the
     * public convenience method, or extract the shared behavior into a common helper.</p>
     */
    public SamplerReturn sampleWithProcessor(AbstractModel model, GeneratorParameters parameters, TensorRef output,
                                              TensorRef logits, TensorRef argMaxScratch, ResponseContext responseContext, Random random,
                                              Optional<LogitsProcessorRef> processor) {
        Objects.requireNonNull(model.sampleOutputRef, "model TensorRef output weights");
        return model.createNextTokenRef(parameters, output, logits, responseContext, random, processor, argMaxScratch);
    }

    /**
     * Runs the complete autoregressive loop against a TensorRef-native execution backend.
     */
    public Response generate(AbstractModel model, GenerationBackendRef backend, UUID sessionId,
                             PromptContext promptContext, GeneratorParameters parameters, GenerateEvent eventFired) {
        Objects.requireNonNull(eventFired, "eventFired");
        try (GenerationStream stream = generateStream(model, backend, sessionId, promptContext, parameters)) {
            for (GeneratedToken token : stream) {
                eventFired.emit(token.token(), token.text());
            }
            return stream.result();
        }
    }

    /**
     * Side-by-side token stream entrypoint. This intentionally has its own loop while the blocking API remains stable.
     */
    public GenerationStream generateStream(AbstractModel model, GenerationBackendRef backend, UUID sessionId,
                                            PromptContext promptContext, GeneratorParameters parameters) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(backend, "backend");
        Objects.requireNonNull(sessionId, "sessionId");
        GenerationStream stream = GenerationStream.open();
        ScheduledFuture<?> timeout = parameters.timeout.map(duration -> STREAM_TIMEOUTS.schedule(() -> {
            stream.fail(new GenerationException("Generation timed out after " + duration));
            stream.close();
        }, duration.toNanos(), TimeUnit.NANOSECONDS)).orElse(null);
        Thread worker = Thread.startVirtualThread(() -> {
            try {
                stream.complete(generateStreamBlocking(model, backend, sessionId, promptContext, parameters, stream));
            } catch (Throwable failure) {
                stream.fail(failure);
            } finally {
                if (timeout != null) {
                    timeout.cancel(false);
                }
            }
        });
        stream.attachWorker(worker);
        return stream;
    }

    private Response generateStreamBlocking(AbstractModel model, GenerationBackendRef backend, UUID sessionId,
                                             PromptContext promptContext, GeneratorParameters parameters,
                                             GenerationStream stream) {
        long start = System.nanoTime();
        ResponseContext context = new ResponseContext(model);
        IncrementalToolCallParser toolParser = model.getToolCallParser().incremental();
        Random random = parameters.seed.map(Random::new).orElseGet(Random::new);
        long[] encoded = model.encodeText(promptContext.getPrompt());
        throwIfInterrupted();
        if (encoded.length > 0 && encoded[0] == model.config.bosToken) {
            encoded = Arrays.copyOfRange(encoded, 1, encoded.length);
        }
        int ntokens = parameters.ntokens.orElse(model.config.contextLength);
        Preconditions.checkArgument(encoded.length < model.config.contextLength && encoded.length < ntokens,
                "Prompt exceeds ntokens");
        if (ntokens > model.config.contextLength) {
            throw new GenerationException(String.format("ntokens %d exceed config length %d", ntokens,
                    model.config.contextLength));
        }
        int[] promptTokens = model.constructPromptTokens(encoded);
        int promptLength = promptTokens.length;
        Optional<LogitsProcessorRef> processor = LogitsProcessorFactory.createRef(model, parameters, sketchesSettings,
                model.reasoningPromptStartsInReasoning(promptContext.getPrompt()));

        try (TensorRef logits = allocateLogits(model);
             TensorRef argMaxScratch = allocateArgMaxScratch(model);
             GenerationBackendRef.GenerationSessionRef session = backend.openRef(sessionId, promptTokens, parameters)) {
            GenerationCursor cursor = GenerationCursor.from(promptTokens, session.prefixLength());
            TensorRef prefillOutput = prefill(model, session, cursor);
            model.emitGenerationDebug(new AbstractModel.GenerationDebugEvent(
                    AbstractModel.GenerationDebugEventType.AFTER_PROMPT_PREFILL,
                    promptTokens, cursor.prefixLength(), cursor.startPosition(),
                    cursor.tokensToProcess().length));
            SamplerReturn sample;
            try (TensorRef output = prefillOutput) {
                if (output.shape().first() > 1) {
                    try (TensorRef lastRow = output.slice((int) output.shape().first() - 1)) {
                        sample = sampleWithProcessor(model, parameters, lastRow, logits, argMaxScratch, context, random, processor);
                    }
                } else {
                    sample = sampleWithProcessor(model, parameters, output, logits, argMaxScratch, context, random, processor);
                }
            }
            int next = sample.token;
            String text = context.add(sample);
            if (toolParser != null) {
                toolParser.accept(text);
            }
            stream.emit(sample.token, text);
            long ttft = System.nanoTime() - start;
            Optional<Response> stop = maybeStopAfterToken(model, parameters, context, promptLength, next, start, ttft,
                    toolParser);
            if (stop.isPresent()) {
                return stop.get();
            }
            for (int position = cursor.decodeStartPosition(); position < ntokens; position++) {
                throwIfInterrupted();
                try (TensorRef output = session.decode(next, position)) {
                    sample = sampleWithProcessor(model, parameters, output, logits, argMaxScratch, context, random, processor);
                }
                next = sample.token;
                session.afterDecode();
                text = context.add(sample);
                if (toolParser != null) {
                    toolParser.accept(text);
                }
                stream.emit(sample.token, text);
                stop = maybeStopAfterToken(model, parameters, context, promptLength, next, start, ttft, toolParser);
                if (stop.isPresent()) {
                    return stop.get();
                }
            }
        }
        Response response = new Response(
                context.responseText.toString(), context.responseTextWithSpecialTokens.toString(),
                FinishReason.MAX_TOKENS, promptLength, context.generatedTokens, 0, 0,
                context.samplerReturnList);
        if (toolParser != null && !toolParser.calls().isEmpty()) response = response.copyWithToolCalls(toolParser.calls());
        return withGenerationTiming(model, model.postProcessResponse(response), start, 0);
    }

    private TensorRef prefill(AbstractModel model, GenerationBackendRef.GenerationSessionRef session,
                              GenerationCursor cursor) {
        try (Timer.Context ignored = InferenceProfiler.timer(model.getMetricRegistry(), "generation.prefill").time()) {
            return session.prefill(cursor);
        }
    }



    private Optional<Response> maybeStopAfterToken(AbstractModel model, GeneratorParameters parameters,
                                                   ResponseContext context, int promptLength, int next, long start, long ttft,
                                                   IncrementalToolCallParser toolParser) {
        if (parameters.maxTokens.isPresent() && context.generatedTokens.size() >= parameters.maxTokens.get()) {
            return Optional.of(buildTimedResponse(model, FinishReason.MAX_TOKENS, promptLength, context, start, ttft, toolParser));
        }
        if (parameters.guidedChoice.isPresent() && parameters.guidedChoice.get().contains(context.responseText.toString())) {
            return Optional.of(buildTimedResponse(model, FinishReason.STOP_TOKEN, promptLength, context, start, ttft, toolParser));
        }
        Optional<Response> stop = model.stopWords(parameters, context, promptLength);
        if (stop.isPresent())
            return Optional.of(model.postProcessResponse(withGenerationTiming(model, stop.get(), start, ttft)));
        if (model.config.eosTokens.contains(next)) {
            FinishReason reason = toolParser != null && !toolParser.calls().isEmpty()
                    ? FinishReason.TOOL_CALLS : FinishReason.STOP_TOKEN;
            return Optional.of(buildTimedResponse(model, reason, promptLength, context, start, ttft, toolParser));
        }
        return Optional.empty();
    }

    private Response buildTimedResponse(AbstractModel model, FinishReason reason, int promptLength,
                                        ResponseContext context, long start, long ttft,
                                        IncrementalToolCallParser toolParser) {
        Response response = new Response(context.responseText.toString(),
                context.responseTextWithSpecialTokens.toString(), reason, promptLength, context.generatedTokens, 0, 0,
                context.samplerReturnList);
        if (toolParser != null && !toolParser.calls().isEmpty()) response = response.copyWithToolCalls(toolParser.calls());
        return model.postProcessResponse(withGenerationTiming(model, response, start, ttft));
    }

    private Response withGenerationTiming(AbstractModel model, Response response, long start, long ttft) {
        double totalMs = (System.nanoTime() - start) / 1_000_000.0;
        double ttftMs = ttft / 1_000_000.0;
        int count = response.generatedTokens == null ? 0 : response.generatedTokens.size();
        double avgMs = count == 0 ? 0.0 : totalMs / count;
        double tokensPerSecond = totalMs <= 0.0 ? 0.0 : count * 1_000.0 / totalMs;
        double decodeMs = Math.max(0.0, totalMs - ttftMs);
        int decodeCount = Math.max(0, count - 1);
        double decodeTokensPerSecond = decodeMs <= 0.0 ? 0.0 : decodeCount * 1_000.0 / decodeMs;
        AbstractModel.logger.info("generation_complete prompt_tokens={} generated_tokens={} total_ms={} ttft_ms={} tokens_per_second={} decode_tokens_per_second={} finish_reason={}",
                response.promptTokens,
                count,
                String.format(java.util.Locale.ROOT, "%.3f", totalMs),
                String.format(java.util.Locale.ROOT, "%.3f", ttftMs),
                String.format(java.util.Locale.ROOT, "%.3f", tokensPerSecond),
                String.format(java.util.Locale.ROOT, "%.3f", decodeTokensPerSecond),
                response.finishReason);
        return response.copyWithTiming(ttftMs, avgMs, totalMs);
    }

    private static void throwIfInterrupted() {
        if (Thread.interrupted()) {
            throw new CancellationException("generation interrupted");
        }
    }

    /**
     * Allocates the reusable native sampler buffers through the model's Lighter allocator.
     */
    public TensorRef allocateLogits(AbstractModel model) {
        return model.getLighter().allocate(io.teknek.reckoning.DType.F32,
                TensorShape.of(1, model.getConfig().vocabularySize));
    }

    public TensorRef allocateArgMaxScratch(AbstractModel model) {
        return model.getLighter().allocate(io.teknek.reckoning.DType.F32, TensorShape.of(1, 2));
    }
}
