package io.teknek.reckoning.embedding;

/**
 * Optional embedding capability for models that support dimension-aware output,
 * such as models trained with Matryoshka Representation Learning.
 */
public interface DimensionAwareEmbedding {
    /**
     * Creates an embedding with the requested output dimension.
     *
     * <p>The implementation owns validation of supported dimensions and must
     * reject dimensions that are not valid for the model.</p>
     *
     * @param input text to embed
     * @param dimensions requested output dimension
     * @return embedding with exactly {@code dimensions} values
     */
    float[] embed(String input, int dimensions);
}
