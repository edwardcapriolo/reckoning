
![Stop thinking so much. Use a reasoning budget.](reasoning_budget.jpg)

Many modern language models support reasoning. They produce a thought stream separately from the model's normal output, commonly inside `<think>` and `</think>` markers.

The thought stream can be verbose. It is common to set `maxTokens` to bound request time, but thinking can consume the entire response budget before the model reaches its normal answer or emits a tool call.

Prompt instructions such as "think briefly" are useful suggestions, but they are not hard limits. The model can ignore them.

## Thinking Budget

Reckoning supports a request-scoped thinking budget. Once the model has entered the reasoning section and generated the configured number of reasoning tokens, Reckoning forces the configured reasoning end sequence through the logits processor. Generation then continues normally, leaving the remaining `maxTokens` budget for the answer or a tool call.

The budget is measured in generated tokens, not characters, and does not stop the request by itself.

```java
PromptContext prompt = model.promptSupport().orElseThrow().builder()
        .addUserMessage("Explain why the sky is blue in one sentence.")
        .build();

GeneratorParameters parameters = new GeneratorParameters()
        .withTemperature(0.0f)
        .withMaxTokens(500)
        .withThinkingTokenBudget(32);

Response response = model.generate(
        UUID.randomUUID(), prompt, parameters, new DoNothingGenerateEvent());
```

The model's reasoning boundaries are configured when the model is served:

```json
{
  "reasoningConfig": {
    "reasoning_start_str": "<think>",
    "reasoning_end_str": "</think>"
  }
}
```

The HTTP equivalent is a top-level request field:

```json
{
  "thinking_token_budget": 32
}
```

## Example

With `maxTokens=500` and no thinking budget, the Qwen3 model continued reasoning well beyond the beginning of the response:

```text
<think>
Okay, the user wants me to explain why the sky is blue in one sentence.
Let me start by recalling what I know about the color of the sky.
I remember that the Earth's atmosphere causes the sky to appear blue.
But how exactly does that work?
...
</think>
```

The same prompt, sampling settings, and maximum output size with `thinkingTokenBudget=32` produced the same first 32 generated tokens, then forced the end marker:

```text
<think>
Okay, the user wants me to explain why the sky is blue in one sentence.
Let me start by recalling what I know about the color of the sky
</think>

The sky appears blue because of the way light interacts with the Earth's atmosphere.
...
```

The important detail is that `</think>` is not appended after generation. It is selected as the next token by the sampling constraint, then entered into the normal model sequence and KV cache. The model can therefore continue generating a normal answer after the forced transition.

## Optional Transition Prefix

Applications may provide a request-specific transition phrase before the true end marker:

```java
GeneratorParameters parameters = new GeneratorParameters()
        .withMaxTokens(500)
        .withThinkingTokenBudget(32)
        .withReasoningEndStrPrefix("This is my final result.");
```

Reckoning tokenizes and forces the prefix followed by `reasoning_end_str`, one token at a time. The prefix is request-scoped; the model configuration still owns only the actual reasoning boundaries.
