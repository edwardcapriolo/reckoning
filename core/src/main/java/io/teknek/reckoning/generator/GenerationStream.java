package io.teknek.reckoning.generator;

import java.util.Iterator;
import java.util.NoSuchElementException;
import java.util.concurrent.CompletionException;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CancellationException;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.UUID;
import io.teknek.reckoning.safetensors.prompt.PromptContext;

/**
 * A blocking iterator over generated tokens with a terminal response available after exhaustion.
 *
 * <p>This is intentionally implemented beside the existing callback-based API. The first version
 * delegates token generation and termination decisions to the existing generator, so EOS, stop
 * strings, and token limits retain their current behavior.</p>
 */
public final class GenerationStream implements Iterable<GeneratedToken>, AutoCloseable {

    private static final Object END = new Object();

    private final BlockingQueue<Object> events = new LinkedBlockingQueue<>(1);
    private final CompletableFuture<Response> result = new CompletableFuture<>();
    private final AtomicBoolean closed = new AtomicBoolean();
    private volatile Thread worker;

    private GenerationStream() {
    }

    public static GenerationStream open() {
        return new GenerationStream();
    }

    /** Collects a stream for internal callers that need a blocking result. */
    public static Response collect(GenerationStream stream) {
        try (stream) {
            for (GeneratedToken ignored : stream) {
                // Drain the stream before reading its terminal response.
            }
            return stream.result();
        }
    }

    /** Compatibility fallback for generator implementations without a direct backend stream. */
    public static GenerationStream start(Generator generator, UUID session, PromptContext promptContext,
            GeneratorParameters parameters) {
        GenerationStream stream = open();
        Thread worker = Thread.startVirtualThread(() -> {
            try {
                Response response = generator.generate(session, promptContext, parameters,
                        (token, text) -> stream.emit(token, text));
                stream.complete(response);
            } catch (Throwable failure) {
                stream.fail(failure);
            }
        });
        stream.attachWorker(worker);
        return stream;
    }

    public void attachWorker(Thread worker) {
        this.worker = worker;
        if (closed.get()) {
            worker.interrupt();
        }
    }

    public void emit(int token, String text) {
        if (closed.get()) {
            throw new GenerationStreamClosedException();
        }
        try {
            events.put(new GeneratedToken(token, text));
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new GenerationStreamClosedException(e);
        }
    }

    public void complete(Response response) {
        result.complete(response);
        signalEnd();
    }

    public void fail(Throwable failure) {
        result.completeExceptionally(failure);
        signalEnd();
    }

    private void signalEnd() {
        if (closed.get()) {
            return;
        }
        try {
            events.put(END);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    /** Returns the terminal response, waiting for generation if necessary. */
    public Response result() {
        return result.join();
    }

    /** Returns whether the generation worker has terminated. */
    public boolean isDone() {
        return result.isDone();
    }

    @Override
    public Iterator<GeneratedToken> iterator() {
        return new Iterator<>() {
            private GeneratedToken next;
            private boolean ended;

            @Override
            public boolean hasNext() {
                if (ended) {
                    return false;
                }
                if (next == null) {
                    Object event;
                    try {
                        event = events.take();
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                        throw new GenerationStreamClosedException(e);
                    }
                    if (event == END) {
                        ended = true;
                        try {
                            result.join();
                        } catch (CompletionException failure) {
                            if (failure.getCause() instanceof RuntimeException runtimeFailure) {
                                throw runtimeFailure;
                            }
                            throw failure;
                        }
                        return false;
                    }
                    next = (GeneratedToken) event;
                }
                return true;
            }

            @Override
            public GeneratedToken next() {
                if (!hasNext()) {
                    throw new NoSuchElementException();
                }
                GeneratedToken token = next;
                next = null;
                return token;
            }
        };
    }

    @Override
    public void close() {
        closed.set(true);
        Thread current = worker;
        if (current != null) {
            current.interrupt();
        }
    }

    private static final class GenerationStreamClosedException extends CancellationException {
        private GenerationStreamClosedException() {
            super("Generation stream closed");
        }

        private GenerationStreamClosedException(InterruptedException cause) {
            super("Generation stream interrupted");
            initCause(cause);
        }
    }
}
