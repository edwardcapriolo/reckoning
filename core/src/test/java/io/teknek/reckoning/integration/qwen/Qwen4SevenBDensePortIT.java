package io.teknek.reckoning.integration.qwen;

import com.fasterxml.jackson.databind.JsonNode;
import io.teknek.reckoning.JsonUtils;
import io.teknek.reckoning.model.AutoModelForCausaLm;
import io.teknek.reckoning.safetensors.fetch.ModelFetcher;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

import java.io.File;
import java.util.stream.IntStream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Red integration gate for the first Qwen4 text checkpoint.
 *
 * <p>The download and artifact assertions should pass. The normal Reckoning loader is expected to
 * fail at the unsupported {@code qwen4_moe_text} model dispatch until the Qwen4 config and runtime
 * are implemented.</p>
 */
@Tag("large-model")
@Tag("model-port-red")
class Qwen4SevenBDensePortIT {
    private static final String OWNER = "Profundal";
    private static final String MODEL = "Qwen4-7B-Dense";
    private static final String INSPECTED_REVISION = "90aa749001d73918cfc10ee185d291a4daa1d029";

    @Test
    void downloadsDevelopmentCheckpointAndAttemptsNormalLoad() throws Exception {
        ModelFetcher fetcher = new ModelFetcher(OWNER, MODEL).withDownload(true);
        File modelDirectory = fetcher.maybeDownload();

        assertTrue(new File(modelDirectory, "config.json").isFile(),
                "Downloaded model must contain config.json: " + modelDirectory);
        assertTrue(new File(modelDirectory, "model.safetensors.index.json").isFile(),
                "Downloaded model must contain the safetensors index: " + modelDirectory);
        assertTrue(new File(modelDirectory, "tokenizer.json").isFile(),
                "Downloaded model must contain tokenizer.json: " + modelDirectory);
        assertTrue(new File(modelDirectory, "tokenizer_config.json").isFile(),
                "Downloaded model must contain tokenizer_config.json: " + modelDirectory);
        assertTrue(new File(modelDirectory, "unmoe_kept_experts.json").isFile(),
                "Downloaded model must contain expert provenance metadata: " + modelDirectory);
        IntStream.rangeClosed(1, 4).forEach(shard -> assertTrue(
                new File(modelDirectory, "model-0000" + shard + "-of-00004.safetensors").isFile(),
                "Downloaded model must contain shard " + shard + ": " + modelDirectory));

        JsonNode config = JsonUtils.om.readTree(new File(modelDirectory, "config.json"));
        assertEquals("qwen4_moe_text", config.path("model_type").asText());
        assertEquals(32, config.path("num_experts").asInt());
        assertEquals(32, config.path("num_experts_per_tok").asInt());

        // ModelFetcher currently resolves main; keep the inspected source revision visible until
        // the fetch API supports immutable refs.
        System.out.printf("QWEN4_7B_DENSE inspectedRevision=%s cache=%s%n",
                INSPECTED_REVISION, modelDirectory);

        // Expected red assertion: AutoModelForCausaLm does not yet dispatch qwen4_moe_text.
        AutoModelForCausaLm.newBuilder(fetcher).buildLocalTransformerModel();
    }
}
