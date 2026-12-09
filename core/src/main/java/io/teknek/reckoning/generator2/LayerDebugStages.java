package io.teknek.reckoning.generator2;

/** Stable Dead Reckoning checkpoint stage names shared by model implementations. */
public final class LayerDebugStages {
    public static final String INPUT = "input";
    public static final String LAYER_OUTPUT = "layer_output";
    public static final String ATTENTION_PROJECTION_INPUT = "attention_projection_input";
    public static final String QUERY_PROJECTION = "query_projection";
    public static final String KEY_PROJECTION = "key_projection";
    public static final String VALUE_PROJECTION = "value_projection";
    public static final String QUERY_NORMALIZED = "query_normalized";
    public static final String KEY_NORMALIZED = "key_normalized";
    public static final String QUERY_ROPE = "query_rope";
    public static final String KEY_ROPE = "key_rope";
    public static final String ATTENTION_VALUE = "attention_value";
    public static final String ATTENTION_OUTPUT_PROJECTION_INPUT = "attention_output_projection_input";
    public static final String ATTENTION_OUTPUT = "attention_output";
    public static final String POST_ATTENTION_NORM = "post_attention_norm";
    public static final String POST_ATTENTION_RESIDUAL = "post_attention_residual";
    public static final String PRE_FF_NORM = "pre_ff_norm";
    public static final String POST_FF_OUTPUT = "post_ff_output";
    public static final String POST_FF_RESIDUAL = "post_ff_residual";
    public static final String LAYER_SCALAR = "layer_scalar";
    public static final String PLE_GATE = "ple_gate";
    public static final String PLE_GATED = "ple_gated";
    public static final String PLE_PROJECTED = "ple_projected";
    public static final String PLE_NORMALIZED = "ple_normalized";
    public static final String POST_PLE = "post_ple";
    public static final String EMBEDDING = "embedding";
    public static final String PLE_INPUT = "ple_input";
    public static final String PLE_TOKEN_IDENTITY = "ple_token_identity";
    public static final String PLE_PROJECTION_SCALED = "ple_projection_scaled";
    public static final String PLE_PROJECTION_NORM = "ple_projection_norm";
    public static final String PLE_COMBINED = "ple_combined";
    public static final String G_PROJ = "g_proj";
    public static final String Q_K_V_PROJ = "q_k_v_proj";
    public static final String SHARED_MLP_PROJECTED = "shared_mlp_projected";
    public static final String SHARED_MLP_HIDDEN = "shared_mlp_hidden";

    private LayerDebugStages() {
    }
}
