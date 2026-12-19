package io.teknek.reckoning.guided;

import io.teknek.reckoning.model.ResponseContext;
import io.teknek.reckoning.tensor2.TensorRef;

import java.util.List;

/** Applies multiple request-time logits constraints in order. */
final class CompositeLogitsProcessorRef implements LogitsProcessorRef {
    private final List<LogitsProcessorRef> processors;

    CompositeLogitsProcessorRef(List<LogitsProcessorRef> processors) {
        this.processors = List.copyOf(processors);
    }

    @Override
    public void process(TensorRef logits, ResponseContext responseContext) {
        processors.forEach(processor -> processor.process(logits, responseContext));
    }

    @Override
    public void accept(int tokenId, ResponseContext responseContext) {
        processors.forEach(processor -> processor.accept(tokenId, responseContext));
    }
}
