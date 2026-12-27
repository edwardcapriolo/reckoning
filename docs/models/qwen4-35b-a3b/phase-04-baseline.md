# Phase 4: Dead Reckoning Baseline

## Status

The red acquisition/loader gate has passed its intended precondition and failed at the expected
unsupported architecture dispatch. The source baseline has not been captured yet.

## First Gate

Test:

```text
core/src/test/java/io/teknek/reckoning/integration/qwen/Qwen4SevenBDensePortIT.java
```

Run it through Failsafe with the `large-model` exclusion cleared:

```bash
MAVEN_OPTS="-XX:TieredStopAtLevel=1" mvn -pl core -Dit.test=Qwen4SevenBDensePortIT \
  -DexcludedITGroups= -Dfailsafe.failIfNoSpecifiedTests=false \
  failsafe:integration-test failsafe:verify
```

The test downloads `Profundal/Qwen4-7B-Dense` through the standard `ModelFetcher`, verifies:

- `config.json`
- `model.safetensors.index.json`
- `tokenizer.json`
- `tokenizer_config.json`
- `unmoe_kept_experts.json`
- all four safetensor shards
- `model_type=qwen4_moe_text`
- `num_experts=32`
- `num_experts_per_tok=32`

It then calls the normal `AutoModelForCausaLm` loader. The expected result is an unsupported-model
failure because `qwen4_moe_text` has not been dispatched yet. This is intentional red evidence that
the artifact acquisition path works.

Observed on macOS:

```text
QWEN4_7B_DENSE inspectedRevision=90aa749001d73918cfc10ee185d291a4daa1d029
cache=/Users/edward.capriolo/.reckoning/Profundal_Qwen4-7B-Dense
Native runtime loaded successfully ... classifier=osx-aarch_64
java.lang.IllegalArgumentException: QWEN4_MOE_TEXT not found in AutoModelForCausaLm
```

This confirms the checkpoint was downloaded and parsed far enough to identify its model type. The
native runtime message is environment metadata, not a Qwen4 failure.

## MoE Interpretation

`Profundal/Qwen4-7B-Dense` remains an MoE architecture:

- `model_type` is `qwen4_moe_text`.
- `architectures` is `Qwen4MoeForCausalLM`.
- The config contains `num_experts=32` and `num_experts_per_tok=32`.
- The index contains packed `mlp.experts.gate_up_proj` and `mlp.experts.down_proj` tensors.
- The index contains `mlp.shared_expert.*` and `mlp.shared_expert_gate.weight` tensors.
- `unmoe_kept_experts.json` maps 32 retained experts back to the original 256-expert layers.

Because all 32 retained experts are selected for every token, the routed portion is dense over the
retained expert set. It is still not an ordinary dense MLP: it has packed expert weights, router
semantics, retained-expert provenance, and a separate gated shared expert. The `Dense` name means
that this community checkpoint has been converted from the original sparse 256-expert model into a
32-expert all-selected variant.

## Fetcher Change

`ModelFetcher.filesToDownload(...)` now includes `unmoe_kept_experts.json`, preserving the selected
checkpoint's expert provenance metadata in the local cache. Existing model downloads are unaffected
unless they contain a file with that exact name.

## Source Baseline After Red Gate

After the loader gate is recorded, add a source-only Transformers runner for the same checkpoint and
capture deterministic JSONL records under `target/`. The runner should record the prompt, token IDs,
runtime metadata, selected tokens, and named intermediate stages described in
`phase-03-source-tests.md`. It must use the inspected checkpoint revision:

```text
90aa749001d73918cfc10ee185d291a4daa1d029
```

The current Java `ModelFetcher` resolves `main`; the printed revision in the red IT records the
inspected source revision but does not yet enforce immutable revision downloads.

## Validation Boundary

No Java Qwen4 model implementation, synthetic checkpoint, or source reference trace is complete yet.
The first successful phase result is only: the real 7B repository downloads, its metadata is
validated, and the expected unsupported-architecture failure is observed.
