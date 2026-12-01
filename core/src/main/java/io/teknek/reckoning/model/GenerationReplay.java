package io.teknek.reckoning.model;

import io.teknek.reckoning.generator.FinishReason;
import io.teknek.reckoning.generator.GeneratedToken;
import io.teknek.reckoning.generator.GeneratorParameters;
import io.teknek.reckoning.generator.Response;
import io.teknek.reckoning.toolcallparser.IncrementalToolCallParser;
import io.teknek.reckoning.safetensors.prompt.ToolCall;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;

/** Replays recorded output tokens through response termination logic without inference. */
public final class GenerationReplay {

    private GenerationReplay() {
    }

    public static Response replay(AbstractModel model, int promptLength,
            List<GeneratedToken> tokens, GeneratorParameters parameters) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(tokens, "tokens");
        Objects.requireNonNull(parameters, "parameters");

        ResponseContext context = new ResponseContext(model);
        IncrementalToolCallParser toolParser = incrementalToolParser(model);
        for (GeneratedToken token : tokens) {
            context.addReplay(token, model.isSpecialToken(token.token()));
            if (toolParser != null) {
                toolParser.accept(token.text());
            }

            Optional<Response> terminal = terminalResponse(model, promptLength, context, token.token(), parameters,
                    model.config == null ? Set.of() : Set.copyOf(model.config.eosTokens), toolParser);
            if (terminal.isPresent()) {
                return finish(model, terminal.get(), toolParser);
            }
        }

        return finish(model, response(model, FinishReason.MAX_TOKENS, promptLength, context, toolParser), toolParser);
    }

    public static Response replay(AbstractModel model, int promptLength,
            List<GeneratedToken> tokens, GeneratorParameters parameters, Set<Integer> eosTokens) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(tokens, "tokens");
        Objects.requireNonNull(parameters, "parameters");
        Objects.requireNonNull(eosTokens, "eosTokens");

        ResponseContext context = new ResponseContext(model);
        IncrementalToolCallParser toolParser = incrementalToolParser(model);
        for (GeneratedToken token : tokens) {
            context.addReplay(token, model.isSpecialToken(token.token()));
            if (toolParser != null) {
                toolParser.accept(token.text());
            }
            Optional<Response> terminal = terminalResponse(model, promptLength, context, token.token(), parameters,
                    eosTokens, toolParser);
            if (terminal.isPresent()) {
                return finish(model, terminal.get(), toolParser);
            }
        }
        return finish(model, response(model, FinishReason.MAX_TOKENS, promptLength, context, toolParser), toolParser);
    }

    private static Optional<Response> terminalResponse(AbstractModel model, int promptLength,
            ResponseContext context, int token, GeneratorParameters parameters, Set<Integer> eosTokens,
            IncrementalToolCallParser toolParser) {
        if (parameters.maxTokens.isPresent()
                && context.generatedTokens.size() >= parameters.maxTokens.get()) {
            return Optional.of(response(model, FinishReason.MAX_TOKENS, promptLength, context, toolParser));
        }
        if (parameters.guidedChoice.isPresent()
                && parameters.guidedChoice.get().contains(context.responseText.toString())) {
            return Optional.of(response(model, FinishReason.STOP_TOKEN, promptLength, context, toolParser));
        }
        Optional<Response> stop = model.stopWords(parameters, context, promptLength);
        if (stop.isPresent()) {
            return stop;
        }
        Optional<Response> tools = model.getToolCallParser().shouldEndTurn(context, promptLength);
        if (tools.isPresent()) {
            return tools;
        }
        if (eosTokens.contains(token)) {
            FinishReason reason = toolParser != null && !toolParser.calls().isEmpty()
                    ? FinishReason.TOOL_CALLS : FinishReason.STOP_TOKEN;
            return Optional.of(response(model, reason, promptLength, context, toolParser));
        }
        return Optional.empty();
    }

    private static Response response(AbstractModel model, FinishReason finishReason,
            int promptLength, ResponseContext context, IncrementalToolCallParser toolParser) {
        Response response = new Response(
                context.responseText.toString(),
                context.responseTextWithSpecialTokens.toString(),
                finishReason,
                promptLength,
                context.generatedTokens,
                0,
                0,
                context.samplerReturnList);
        if (toolParser != null && !toolParser.calls().isEmpty()) {
            response = response.copyWithToolCalls(toolParser.calls());
        }
        ReasoningTextSplitter.Part split = new ReasoningTextSplitter()
                .accept(response.responseTextWithSpecialTokens);
        return response.copyWithText(split.content(), response.responseTextWithSpecialTokens, split.reasoning());
    }

    private static Response finish(AbstractModel model, Response response, IncrementalToolCallParser toolParser) {
        Response result = response;
        if (toolParser != null && !toolParser.calls().isEmpty()) {
            result = result.copyWithToolCalls(toolParser.calls());
        }
        ReasoningTextSplitter.Part split = new ReasoningTextSplitter()
                .accept(result.responseTextWithSpecialTokens);
        return model.postProcessResponse(result.copyWithText(
                split.content(), result.responseTextWithSpecialTokens, split.reasoning()));
    }

    private static IncrementalToolCallParser incrementalToolParser(AbstractModel model) {
        return model.getToolCallParser() == null ? null : model.getToolCallParser().incremental();
    }
}
