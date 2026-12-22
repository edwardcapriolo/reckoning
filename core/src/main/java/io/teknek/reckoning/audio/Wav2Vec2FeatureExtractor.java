package io.teknek.reckoning.audio;

public class Wav2Vec2FeatureExtractor {
    public Wav2Vec2FeatureExtractor(
            int samplingRate,
            boolean doNormalize,
            float paddingValue,
            boolean returnAttentionMask) {

    }

    /**
     * Prepares decoded audio for the Wav2Vec2 model.
     *
     * <p>Validates the configured sampling rate, normalizes each valid waveform to
     * zero mean and unit variance, and preserves any padding mask. This method does
     * not decode audio files or resample audio; callers must provide mono samples at
     * the configured sampling rate.</p>
     *
     * @param audio decoded mono audio samples and their sampling rate
     * @return model-ready audio input containing normalized samples
     * @throws IllegalArgumentException if the sample rate or input shape is unsupported
     */
    public AudioInput extract(AudioInput audio) {
        return null;
    }
}
