package io.teknek.reckoning.generator;

import io.teknek.reckoning.safetensors.prompt.PromptContext;
import io.teknek.reckoning.model.GenerateEvent;

import java.io.Closeable;
import java.util.Optional;
import java.util.UUID;
import java.util.function.BiConsumer;

public interface Generator extends Closeable {

    Response generate(UUID session, PromptContext promptContext, GeneratorParameters generatorParameters,
            GenerateEvent onTokenWithTimings);

    /**
     * Generate tokens from a prompt
     *
     * @param session the session id
     * @param promptContext the prompt context
     * @param onTokenWithTimings a callback for each token generated
     * @return the response
     */
    /** Starts the side-by-side token stream API. */
    default GenerationStream generateStream(UUID session, PromptContext promptContext,
            GeneratorParameters generatorParameters) {
        return GenerationStream.start(this, session, promptContext, generatorParameters);
    }


}
