package io.teknek.reckoning.model.qwen4;

import com.fasterxml.jackson.annotation.JsonCreator;
import com.fasterxml.jackson.annotation.JsonProperty;
import io.teknek.reckoning.math.ActivationFunction;
import io.teknek.reckoning.safetensors.Config;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * Configuration for the text-only Qwen4 hybrid linear/full-attention model.
 *
 * <p>This deliberately does not extend {@code Qwen3MoeConfig}. Qwen4 uses recurrent linear
 * attention, a sparse-attention indexer, hyper-connections, PLE, and packed expert weights that
 * have different configuration and execution contracts.</p>
 */
public class Qwen4MoeTextConfig extends Config {
    public static final String LINEAR_ATTENTION = "linear_attention";
    public final boolean attentionBias;
    public final float attentionDropout;
    public final int fullAttentionInterval;
    public final int hcCount;
    public final int hcLowrank;
    public final int headsPerNgram;
    public final int indexerBudget;
    public final int indexerCompressRatio;
    public final int indexerHeadDim;
    public final int indexerKvHeads;
    public final int indexerNHeads;
    public final List<String> layerTypes;
    public final int linearConvKernelDim;
    public final int linearKeyHeadDim;
    public final int linearNumKeyHeads;
    public final int linearNumValueHeads;
    public final int linearValueHeadDim;
    public final int makeNgramVocabSizeDivisibleBy;
    public final String mambaSsmDType;
    public final int moeIntermediateSize;
    public final int mtpNumHiddenLayers;
    public final boolean mtpUseDedicatedEmbeddings;
    public final int ngramSize;
    public final int ngramVocabSizeBase;
    public final int numExperts;
    public final int numExpertsPerToken;
    public final String outputGateType;
    public final boolean outputRouterLogits;
    public final float partialRotaryFactor;
    public final int pleConvKernelSize;
    public final int pleEmbedDim;
    public final List<Integer> pleLayerIds;
    public final float routerAuxLossCoef;
    public final int sharedExpertIntermediateSize;
    public final int splitNgramParts;
    public final boolean tieWordEmbeddings;
    public final boolean useCache;
    public final Map<String, Object> ropeParameters;

    @JsonCreator
    public Qwen4MoeTextConfig(
            @JsonProperty("max_position_embeddings") int contextLength,
            @JsonProperty("hidden_size") int embeddingLength,
            @JsonProperty("intermediate_size") Integer intermediateSize,
            @JsonProperty("num_attention_heads") int numberOfHeads,
            @JsonProperty("num_key_value_heads") Integer numberOfKeyValueHeads,
            @JsonProperty("num_hidden_layers") int numberOfLayers,
            @JsonProperty("rms_norm_eps") float layerNormEps,
            @JsonProperty("vocab_size") int vocabularySize,
            @JsonProperty("bos_token_id") Integer bosToken,
            @JsonProperty("eos_token_id") Object eosToken,
            @JsonProperty("hidden_act") ActivationFunction.Type activationFunction,
            @JsonProperty("rope_theta") Double ropeTheta,
            @JsonProperty("rope_parameters") Map<String, Object> ropeParameters,
            @JsonProperty("head_dim") Integer headDim,
            @JsonProperty("architectures") List<String> architectures,
            @JsonProperty("attention_bias") Boolean attentionBias,
            @JsonProperty("attention_dropout") Float attentionDropout,
            @JsonProperty("full_attention_interval") Integer fullAttentionInterval,
            @JsonProperty("hc_count") Integer hcCount,
            @JsonProperty("hc_lowrank") Integer hcLowrank,
            @JsonProperty("heads_per_ngram") Integer headsPerNgram,
            @JsonProperty("indexer_budget") Integer indexerBudget,
            @JsonProperty("indexer_compress_ratio") Integer indexerCompressRatio,
            @JsonProperty("indexer_head_dim") Integer indexerHeadDim,
            @JsonProperty("indexer_kv_heads") Integer indexerKvHeads,
            @JsonProperty("indexer_n_heads") Integer indexerNHeads,
            @JsonProperty("layer_types") List<String> layerTypes,
            @JsonProperty("linear_conv_kernel_dim") Integer linearConvKernelDim,
            @JsonProperty("linear_key_head_dim") Integer linearKeyHeadDim,
            @JsonProperty("linear_num_key_heads") Integer linearNumKeyHeads,
            @JsonProperty("linear_num_value_heads") Integer linearNumValueHeads,
            @JsonProperty("linear_value_head_dim") Integer linearValueHeadDim,
            @JsonProperty("make_ngram_vocab_size_divisible_by") Integer makeNgramVocabSizeDivisibleBy,
            @JsonProperty("mamba_ssm_dtype") String mambaSsmDType,
            @JsonProperty("moe_intermediate_size") Integer moeIntermediateSize,
            @JsonProperty("mtp_num_hidden_layers") Integer mtpNumHiddenLayers,
            @JsonProperty("mtp_use_dedicated_embeddings") Boolean mtpUseDedicatedEmbeddings,
            @JsonProperty("ngram_size") Integer ngramSize,
            @JsonProperty("ngram_vocab_size_base") Integer ngramVocabSizeBase,
            @JsonProperty("num_experts") Integer numExperts,
            @JsonProperty("num_experts_per_tok") Integer numExpertsPerToken,
            @JsonProperty("output_gate_type") String outputGateType,
            @JsonProperty("output_router_logits") Boolean outputRouterLogits,
            @JsonProperty("partial_rotary_factor") Float partialRotaryFactor,
            @JsonProperty("ple_conv_kernel_size") Integer pleConvKernelSize,
            @JsonProperty("ple_embed_dim") Integer pleEmbedDim,
            @JsonProperty("ple_layer_ids") List<Integer> pleLayerIds,
            @JsonProperty("router_aux_loss_coef") Float routerAuxLossCoef,
            @JsonProperty("shared_expert_intermediate_size") Integer sharedExpertIntermediateSize,
            @JsonProperty("split_ngram_parts") Integer splitNgramParts,
            @JsonProperty("tie_word_embeddings") Boolean tieWordEmbeddings,
            @JsonProperty("use_cache") Boolean useCache
    ) {
        super(contextLength, embeddingLength,
                effectiveIntermediateSize(intermediateSize, sharedExpertIntermediateSize),
                numberOfHeads, numberOfKeyValueHeads == null ? numberOfHeads : numberOfKeyValueHeads,
                numberOfLayers, layerNormEps, vocabularySize, bosToken == null ? 0 : bosToken,
                toIntList(eosToken), activationFunction, ropeTheta(ropeTheta, ropeParameters), null,
                null, headDim == null ? embeddingLength / numberOfHeads : headDim,
                null, null, null, null, null, null, architectures);
        this.attentionBias = Boolean.TRUE.equals(attentionBias);
        this.attentionDropout = attentionDropout == null ? 0.0f : attentionDropout;
        this.fullAttentionInterval = positiveOrDefault(fullAttentionInterval, 4, "full_attention_interval");
        this.hcCount = positiveOrDefault(hcCount, 4, "hc_count");
        this.hcLowrank = positiveOrDefault(hcLowrank, 320, "hc_lowrank");
        this.headsPerNgram = positiveOrDefault(headsPerNgram, 8, "heads_per_ngram");
        this.indexerBudget = positiveOrDefault(indexerBudget, 2048, "indexer_budget");
        this.indexerCompressRatio = positiveOrDefault(indexerCompressRatio, 4, "indexer_compress_ratio");
        this.indexerHeadDim = positiveOrDefault(indexerHeadDim, 128, "indexer_head_dim");
        this.indexerKvHeads = positiveOrDefault(indexerKvHeads, 1, "indexer_kv_heads");
        this.indexerNHeads = positiveOrDefault(indexerNHeads, 4, "indexer_n_heads");
        this.layerTypes = layerTypes == null
                ? defaultLayerTypes(numberOfLayers, this.fullAttentionInterval)
                : List.copyOf(layerTypes);
        this.linearConvKernelDim = positiveOrDefault(linearConvKernelDim, 4, "linear_conv_kernel_dim");
        this.linearKeyHeadDim = positiveOrDefault(linearKeyHeadDim, 128, "linear_key_head_dim");
        this.linearNumKeyHeads = positiveOrDefault(linearNumKeyHeads, 16, "linear_num_key_heads");
        this.linearNumValueHeads = positiveOrDefault(linearNumValueHeads, 32, "linear_num_value_heads");
        this.linearValueHeadDim = positiveOrDefault(linearValueHeadDim, 128, "linear_value_head_dim");
        this.makeNgramVocabSizeDivisibleBy = positiveOrDefault(makeNgramVocabSizeDivisibleBy, 128,
                "make_ngram_vocab_size_divisible_by");
        this.mambaSsmDType = mambaSsmDType == null ? "float32" : mambaSsmDType;
        this.moeIntermediateSize = positiveOrDefault(moeIntermediateSize, 512, "moe_intermediate_size");
        this.mtpNumHiddenLayers = nonNegativeOrDefault(mtpNumHiddenLayers, 0, "mtp_num_hidden_layers");
        this.mtpUseDedicatedEmbeddings = Boolean.TRUE.equals(mtpUseDedicatedEmbeddings);
        this.ngramSize = positiveOrDefault(ngramSize, 3, "ngram_size");
        this.ngramVocabSizeBase = positiveOrDefault(ngramVocabSizeBase, 20_000_000, "ngram_vocab_size_base");
        this.numExperts = positiveOrDefault(numExperts, 128, "num_experts");
        this.numExpertsPerToken = positiveOrDefault(numExpertsPerToken, 8, "num_experts_per_tok");
        this.outputGateType = outputGateType == null ? activationFunction.name().toLowerCase() : outputGateType;
        this.outputRouterLogits = Boolean.TRUE.equals(outputRouterLogits);
        this.partialRotaryFactor = partialRotaryFactor == null ? 1.0f : positive(partialRotaryFactor,
                "partial_rotary_factor");
        this.pleConvKernelSize = positiveOrDefault(pleConvKernelSize, 4, "ple_conv_kernel_size");
        this.pleEmbedDim = positiveOrDefault(pleEmbedDim, embeddingLength, "ple_embed_dim");
        this.pleLayerIds = pleLayerIds == null ? List.of() : List.copyOf(pleLayerIds);
        this.routerAuxLossCoef = routerAuxLossCoef == null ? 0.001f : routerAuxLossCoef;
        this.sharedExpertIntermediateSize = positiveOrDefault(sharedExpertIntermediateSize, 512,
                "shared_expert_intermediate_size");
        this.splitNgramParts = positiveOrDefault(splitNgramParts, 512, "split_ngram_parts");
        this.tieWordEmbeddings = Boolean.TRUE.equals(tieWordEmbeddings);
        this.useCache = useCache == null || useCache;
        this.ropeParameters = ropeParameters;

        if (this.numExpertsPerToken > this.numExperts) {
            throw new IllegalArgumentException("num_experts_per_tok must be <= num_experts");
        }
        if (this.linearNumValueHeads % this.linearNumKeyHeads != 0) {
            throw new IllegalArgumentException("linear_num_value_heads must be divisible by linear_num_key_heads");
        }
        if (this.layerTypes.size() != numberOfLayers) {
            throw new IllegalArgumentException("layer_types must contain one entry per layer");
        }
        if (this.partialRotaryFactor > 1.0f) {
            throw new IllegalArgumentException("partial_rotary_factor must be <= 1");
        }
    }

    public boolean isLinearAttentionLayer(int layerIndex) {
        return LINEAR_ATTENTION.equals(layerTypes.get(layerIndex));
    }

    public boolean isFullAttentionLayer(int layerIndex) {
        return "full_attention".equals(layerTypes.get(layerIndex));
    }

    private static int effectiveIntermediateSize(Integer intermediateSize, Integer sharedExpertIntermediateSize) {
        return positiveOrDefault(intermediateSize, positiveOrDefault(sharedExpertIntermediateSize, 512,
                "shared_expert_intermediate_size"), "intermediate_size");
    }

    private static List<String> defaultLayerTypes(int layers, int fullAttentionInterval) {
        List<String> result = new ArrayList<>(layers);
        for (int i = 0; i < layers; i++) {
            result.add((i + 1) % fullAttentionInterval == 0 ? "full_attention" : LINEAR_ATTENTION);
        }
        return List.copyOf(result);
    }

    private static Double ropeTheta(Double ropeTheta, Map<String, Object> ropeParameters) {
        if (ropeParameters != null && ropeParameters.get("rope_theta") instanceof Number number) {
            return number.doubleValue();
        }
        return ropeTheta == null ? 10_000_000.0 : ropeTheta;
    }

    private static List<Integer> toIntList(Object eosToken) {
        if (eosToken == null) {
            return List.of();
        }
        if (eosToken instanceof Number number) {
            return List.of(number.intValue());
        }
        if (eosToken instanceof List<?> values) {
            return values.stream().map(value -> ((Number) value).intValue()).toList();
        }
        throw new IllegalArgumentException("Unsupported eos_token_id: " + eosToken);
    }

    private static int positiveOrDefault(Integer value, int defaultValue, String name) {
        int result = value == null ? defaultValue : value;
        if (result <= 0) {
            throw new IllegalArgumentException(name + " must be positive");
        }
        return result;
    }

    private static int nonNegativeOrDefault(Integer value, int defaultValue, String name) {
        int result = value == null ? defaultValue : value;
        if (result < 0) {
            throw new IllegalArgumentException(name + " must be non-negative");
        }
        return result;
    }

    private static float positive(float value, String name) {
        if (!(value > 0.0f)) {
            throw new IllegalArgumentException(name + " must be positive");
        }
        return value;
    }
}
