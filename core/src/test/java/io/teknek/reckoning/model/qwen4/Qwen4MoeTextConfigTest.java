package io.teknek.reckoning.model.qwen4;

import io.teknek.reckoning.JsonUtils;
import com.fasterxml.jackson.databind.exc.ValueInstantiationException;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class Qwen4MoeTextConfigTest {
    @Test
    void parsesProfundalQwen4ShapeAndUsesSharedExpertWidthWhenIntermediateSizeIsAbsent() throws Exception {
        Qwen4MoeTextConfig config = JsonUtils.om.readValue(PROFUNDAL_CONFIG, Qwen4MoeTextConfig.class);

        assertEquals(1_048_576, config.contextLength);
        assertEquals(2_048, config.embeddingLength);
        assertEquals(512, config.hiddenLength);
        assertEquals(16, config.numberOfHeads);
        assertEquals(2, config.numberOfKeyValueHeads);
        assertEquals(256, config.headSize);
        assertEquals(40, config.numberOfLayers);
        assertEquals(32, config.numExperts);
        assertEquals(32, config.numExpertsPerToken);
        assertEquals(16, config.linearNumKeyHeads);
        assertEquals(32, config.linearNumValueHeads);
        assertEquals(List.of(2), config.pleLayerIds);
        assertEquals(0, config.mtpNumHiddenLayers);
        assertEquals("float32", config.mambaSsmDType);
        assertTrue(config.isLinearAttentionLayer(0));
        assertTrue(config.isFullAttentionLayer(3));
        assertFalse(config.isFullAttentionLayer(2));
    }

    @Test
    void defaultsLayerPatternAndQwen4SpecificWidths() throws Exception {
        Qwen4MoeTextConfig config = JsonUtils.om.readValue(PROFUNDAL_CONFIG
                .replace("\"num_hidden_layers\": 40", "\"num_hidden_layers\": 8"), Qwen4MoeTextConfig.class);

        assertEquals(List.of("linear_attention", "linear_attention", "linear_attention", "full_attention",
                        "linear_attention", "linear_attention", "linear_attention", "full_attention"),
                config.layerTypes);
        assertEquals(2048, config.indexerBudget);
        assertEquals(128, config.indexerHeadDim);
        assertEquals(120000, config.ngramVocabSizeBase);
        assertEquals(4, config.splitNgramParts);
    }

    @Test
    void rejectsLayerTypeCountThatDoesNotMatchLayerCount() {
        ValueInstantiationException failure = assertThrows(ValueInstantiationException.class,
                () -> JsonUtils.om.readValue(PROFUNDAL_CONFIG
                        .replace("\"layer_types\": null",
                                "\"layer_types\": [\"linear_attention\", \"linear_attention\", "
                                        + "\"linear_attention\", \"full_attention\"]")
                        .replace("\"num_hidden_layers\": 40", "\"num_hidden_layers\": 5"), Qwen4MoeTextConfig.class));
        assertTrue(failure.getCause() instanceof IllegalArgumentException);
    }

    private static final String PROFUNDAL_CONFIG = """
            {
              "architectures": ["Qwen4MoeForCausalLM"],
              "model_type": "qwen4_moe_text",
              "attention_bias": false,
              "attention_dropout": 0.0,
              "full_attention_interval": 4,
              "hc_count": 4,
              "hc_lowrank": 256,
              "head_dim": 256,
              "heads_per_ngram": 8,
              "hidden_act": "silu",
              "hidden_size": 2048,
              "indexer_budget": 2048,
              "indexer_compress_ratio": 4,
              "indexer_head_dim": 128,
              "indexer_kv_heads": 1,
              "indexer_n_heads": 4,
              "layer_types": null,
              "linear_conv_kernel_dim": 4,
              "linear_key_head_dim": 128,
              "linear_num_key_heads": 16,
              "linear_num_value_heads": 32,
              "linear_value_head_dim": 128,
              "make_ngram_vocab_size_divisible_by": 512,
              "mamba_ssm_dtype": "float32",
              "max_position_embeddings": 1048576,
              "moe_intermediate_size": 512,
              "mtp_num_hidden_layers": 0,
              "mtp_use_dedicated_embeddings": false,
              "ngram_size": 3,
              "ngram_vocab_size_base": 120000,
              "num_attention_heads": 16,
              "num_experts": 32,
              "num_experts_per_tok": 32,
              "num_hidden_layers": 40,
              "num_key_value_heads": 2,
              "output_gate_type": "sigmoid",
              "output_router_logits": false,
              "pad_token_id": null,
              "partial_rotary_factor": 0.25,
              "ple_conv_kernel_size": 4,
              "ple_embed_dim": 2048,
              "ple_layer_ids": [2],
              "rms_norm_eps": 1e-6,
              "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
              "router_aux_loss_coef": 0.001,
              "shared_expert_intermediate_size": 512,
              "split_ngram_parts": 4,
              "tie_word_embeddings": false,
              "use_cache": true,
              "vocab_size": 248320
            }
            """;
}
