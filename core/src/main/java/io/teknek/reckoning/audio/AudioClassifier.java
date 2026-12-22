package io.teknek.reckoning.audio;

import java.util.Map;

/** Classifies an already-prepared audio input. */
public interface AudioClassifier extends AutoCloseable {

    /**
     * Returns scores keyed by the labels defined by the loaded audio checkpoint.
     *
     * @param input normalized audio samples prepared for the model
     * @return label scores
     */
    Map<String, Float> classify(AudioInput input);

    @Override
    default void close() {
        // Implementations owning model tensors should release them here.
    }
}
