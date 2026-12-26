package io.teknek.reckoning.embedding;

import com.fasterxml.jackson.databind.JsonNode;
import io.teknek.reckoning.JsonUtils;
import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.model.AutoModelForEmbeddings;
import io.teknek.reckoning.safetensors.fetch.ModelFetcher;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

import java.io.File;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/** Real-checkpoint parity gate for one fixed EmbeddingGemma 2 Python reference result. */
class EmbeddingGemma2ReferenceParityTest {
    private static final String TEXT = "This is a test document about machine learning";
    @Test
    @Tag("large-model")
    void matchesPythonReferenceForKnownDocument() throws Exception {
        ModelFetcher fetcher = new ModelFetcher("google", "embeddinggemma-2");
        File modelDirectory = fetcher.maybeDownload();
        try (AbstractModel model = AutoModelForEmbeddings.newBuilder(fetcher).buildLocalEmbeddingModel()) {
            int[] tokenIds = model.getTokenizer().encode(TEXT).inputIds();
            JsonNode reference = referenceFixture();
            assertEquals(reference.get("text").asText(), TEXT);
            int[] expectedTokenIds = JsonUtils.om.convertValue(reference.get("tokenIds"), int[].class);
            assertArrayEquals(expectedTokenIds, tokenIds, Arrays.toString(tokenIds));
            float[] embedding = model.embed(TEXT, PoolingType.AVG);
            float[] expectedEmbedding = JsonUtils.om.convertValue(reference.get("embedding"), float[].class);
            assertEquals(expectedEmbedding.length, embedding.length);
            if (reference.has("dimension")) {
                assertEquals(reference.get("dimension").asInt(), embedding.length);
            }
            for (int index = 0; index < expectedEmbedding.length; index++) {
                assertEquals(expectedEmbedding[index], embedding[index], 3.0e-3f,
                        "embedding index=" + index);
            }
            double norm = 0.0;
            for (float value : embedding) norm += (double) value * value;
            double expectedNorm = reference.has("l2Norm") ? reference.get("l2Norm").asDouble() : 1.0;
            assertEquals(expectedNorm, Math.sqrt(norm), 2.0e-3);

            DimensionAwareEmbedding dimensionAware = model.dimensionAwareEmbedding().orElseThrow();
            for (int dimension : new int[] {128, 256, 512, 768}) {
                float[] truncated = dimensionAware.embed(TEXT, dimension);
                assertEquals(dimension, truncated.length);
                double truncatedNorm = 0.0;
                for (float value : truncated) truncatedNorm += (double) value * value;
                assertEquals(1.0, Math.sqrt(truncatedNorm), 1.0e-3,
                        "normalized dimension=" + dimension);

                JsonNode matryoshka = reference.path("matryoshka").path(Integer.toString(dimension));
                float[] expectedDimension = matryoshka.has("embedding")
                        ? JsonUtils.om.convertValue(matryoshka.get("embedding"), float[].class)
                        : null;
                if (expectedDimension != null) {
                    for (int index = 0; index < dimension; index++) {
                        assertEquals(expectedDimension[index], truncated[index], 2.0e-3f,
                                "direct reference dimension=" + dimension + " index=" + index);
                    }
                    continue;
                }
                float expectedPrefixNorm = 0.0f;
                for (int index = 0; index < dimension; index++) {
                    expectedPrefixNorm += expectedEmbedding[index] * expectedEmbedding[index];
                }
                expectedPrefixNorm = (float) Math.sqrt(expectedPrefixNorm);
                for (int index = 0; index < dimension; index++) {
                    float expected = expectedEmbedding[index] / expectedPrefixNorm;
                    assertEquals(expected, truncated[index], 2.0e-3f,
                            "embedding dimension=" + dimension + " index=" + index);
                }
            }
        }
    }

    private static JsonNode referenceFixture() throws Exception {
        for (Path generated : new Path[] {
                Path.of("core", "target", "embedding-gemma2-transformers-reference.json"),
                Path.of("target", "embedding-gemma2-transformers-reference.json")}) {
            if (Files.isRegularFile(generated)) {
                JsonNode cases = JsonUtils.om.readTree(generated.toFile()).path("cases");
                for (JsonNode candidate : cases) {
                    if (TEXT.equals(candidate.path("text").asText())) return candidate;
                }
            }
        }
        InputStream stream = EmbeddingGemma2ReferenceParityTest.class.getResourceAsStream(
                "/embed_gemma2.json");
        if (stream == null) {
            throw new IllegalStateException("Missing embed_gemma2.json; generate it with "
                    + "core/scripts/embedding_gemma2_reference.py");
        }
        try (stream) {
            return JsonUtils.om.readTree(stream);
        }
    }
}
