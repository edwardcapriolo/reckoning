package io.teknek.reckoning.model;

import io.teknek.reckoning.audio.AudioClassifier;
import io.teknek.reckoning.safetensors.fetch.ModelFetcher;

/** Entry point reserved for Hugging Face audio sequence-classification models. */
public final class AutoModelForAudioClassification {
    private AutoModelForAudioClassification() {
    }

    public static AudioClassifier fromPretrained(ModelFetcher fetcher) {
        return newBuilder(fetcher).build();
    }

    public static Builder newBuilder(ModelFetcher fetcher) {
        return new Builder(fetcher);
    }

    public static final class Builder {
        private final ModelFetcher fetcher;

        public Builder(ModelFetcher fetcher) {
            this.fetcher = fetcher;
        }

        public AudioClassifier build() {
            throw new UnsupportedOperationException(
                    "Audio classification models are not implemented yet: " + fetcher);
        }
    }
}
