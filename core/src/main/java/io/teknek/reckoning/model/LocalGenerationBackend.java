package io.teknek.reckoning.model;

import io.teknek.reckoning.generator.GeneratorParameters;
import io.teknek.reckoning.tensor.kv.KvCacheSession;
import io.teknek.reckoning.tensor2.TensorRef;
import io.teknek.reckoning.generator2.ForwardContext;

import java.util.Optional;
import java.util.UUID;

/**
 * Local generation backend backed by one in-process transformer executor.
 *
 * <p>This backend owns the local KV state for a generation request. The shared {@link GenerationEngineRef} handles token
 * sampling and stop conditions.</p>
 */
public final class LocalGenerationBackend implements GenerationBackendRef {
    private final AbstractModel model;

    public LocalGenerationBackend(AbstractModel model) {
        this.model = java.util.Objects.requireNonNull(model, "model");
    }

    @Override
    public void close() {
    }

    @Override
    public GenerationSessionRef openRef(UUID sessionId, int[] promptTokens, GeneratorParameters parameters) {
        if (!model.usesKvCache2Generation()) {
            throw new UnsupportedOperationException("TensorRef generation requires KV-cache v2");
        }
        return new LocalTensorRefGenerationSession(sessionId, promptTokens, parameters);
    }

    private final class LocalTensorRefGenerationSession implements GenerationSessionRef {
        private final int[] promptTokens;
        private final Optional<String> effectiveCacheSalt;
        private final KvCacheSession kvSession;
        private final ForwardContext forwardContext;
        private final int prefixLength;

        private LocalTensorRefGenerationSession(UUID sessionId, int[] promptTokens,
                GeneratorParameters parameters) {
            this.promptTokens = promptTokens;
            this.effectiveCacheSalt = withActiveAdapterScope(parameters.cacheSalt);
            this.kvSession = model.newKvCacheSession();
            this.forwardContext = model.newForwardContext(sessionId, 1);
            this.prefixLength = model.restoreSharedPrefixToKvSession(promptTokens, effectiveCacheSalt, kvSession);
            if (prefixLength > 0) {
                model.emitGenerationDebug(new AbstractModel.GenerationDebugEvent(
                        AbstractModel.GenerationDebugEventType.AFTER_PREFIX_COPY,
                        promptTokens, prefixLength, prefixLength, promptTokens.length - prefixLength));
            }
        }

        @Override
        public int prefixLength() {
            return prefixLength;
        }

        @Override
        public ForwardContext forwardContext() {
            return forwardContext;
        }

        @Override
        public TensorRef prefill(GenerationCursor cursor) {
            TensorRef last;
            if (cursor.hasTokensToProcess()) {
                last = model.batchForwardRef(cursor.tokensToProcess(), cursor.startPosition(), kvSession,
                        Optional.empty(), forwardContext);
                model.storeSharedPrefixFromKvSession(promptTokens, kvSession, effectiveCacheSalt);
            } else {
                kvSession.crop(cursor.replayPosition());
                    last = model.forwardRef(cursor.replayToken(), cursor.replayPosition(), kvSession,
                            Optional.empty(), forwardContext);
            }
            return last;
        }

        @Override
        public TensorRef decode(int tokenId, int position) {
            return model.forwardRef(tokenId, position, kvSession, Optional.empty(), forwardContext);
        }

        @Override
        public void close() {
            kvSession.close();
            if (forwardContext instanceof AutoCloseable closeable) {
                try {
                    closeable.close();
                } catch (Exception e) {
                    throw new RuntimeException("Failed to close generation forward context", e);
                }
            }
        }
    }

    /**
     * Namespaces shared KVCache2 prefix blocks by active LoRA adapter so cached KV state is not reused across different
     * effective weights.
     */
    private Optional<String> withActiveAdapterScope(Optional<String> callerSalt) {
        Optional<String> adapterId = model.activeLoraAdapterId();
        if (adapterId.isEmpty()) {
            return callerSalt;
        }
        return Optional.of("lora:" + adapterId.get() + "|" + callerSalt.orElse(""));
    }

}
