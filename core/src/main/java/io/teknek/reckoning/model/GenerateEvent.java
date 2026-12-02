package io.teknek.reckoning.model;

public interface GenerateEvent {
    /**
     *
     * @param next the token returned from the inference pipeline
     * @param text decoded by the tokenizer
     */
    void emit(int next, String text);
}
