package net.reckoning.http;

import com.fasterxml.jackson.databind.node.ObjectNode;
import io.teknek.reckoning.JsonUtils;
import java.io.IOException;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;

/** Owns the concurrent lifecycle of one server-sent-events generation. */
final class SseGenerationSession implements AutoCloseable {

    private static final Logger LOGGER = LoggerFactory.getLogger(SseGenerationSession.class);

    private enum State { OPEN, COMPLETED, FAILED, CANCELLED }

    private final SseEmitter emitter;
    private final ScheduledExecutorService scheduler;
    private final AtomicReference<State> state = new AtomicReference<>(State.OPEN);
    private volatile Thread worker;
    private volatile ScheduledFuture<?> heartbeat;
    private final AtomicReference<Runnable> generationCancellation = new AtomicReference<>();

    SseGenerationSession(SseEmitter emitter, ScheduledExecutorService scheduler) {
        this.emitter = emitter;
        this.scheduler = scheduler;
        emitter.onCompletion(this::cancel);
        emitter.onTimeout(this::cancel);
        emitter.onError(ignored -> cancel());
        heartbeat = scheduler.scheduleAtFixedRate(
                () -> send(SseEmitter.event().comment("keepalive")), 1, 1, TimeUnit.SECONDS);
    }

    void start(Runnable generation) {
        Thread thread = Thread.startVirtualThread(() -> {
            worker = Thread.currentThread();
            try {
                generation.run();
            } catch (Throwable failure) {
                fail(failure);
            }
        });
        worker = thread;
    }

    void attachGenerationCancellation(Runnable cancellation) {
        if (state.get() == State.OPEN && generationCancellation.compareAndSet(null, cancellation)) {
            if (state.get() != State.OPEN && generationCancellation.compareAndSet(cancellation, null)) {
                cancellation.run();
            }
        } else {
            cancellation.run();
        }
    }

    boolean isOpen() {
        return state.get() == State.OPEN;
    }

    void send(Object event) {
        if (!isOpen()) {
            return;
        }
        try {
            if (event instanceof SseEmitter.SseEventBuilder builder) {
                emitter.send(builder);
            } else if (event instanceof ObjectNode objectNode) {
                emitter.send(JsonUtils.om.writeValueAsString(objectNode));
            } else {
                emitter.send(event);
            }
        } catch (IOException | RuntimeException failure) {
            LOGGER.debug("SSE client disconnected while sending event", failure);
            cancel();
        }
    }

    void complete() {
        if (state.compareAndSet(State.OPEN, State.COMPLETED)) {
            stopHeartbeat();
            emitter.complete();
        }
    }

    void fail(Throwable failure) {
        if (state.compareAndSet(State.OPEN, State.FAILED)) {
            stopHeartbeat();
            emitter.completeWithError(failure);
        }
    }

    private void cancel() {
        if (state.compareAndSet(State.OPEN, State.CANCELLED)) {
            stopHeartbeat();
            Thread current = worker;
            if (current != null && current != Thread.currentThread()) {
                current.interrupt();
            }
            Runnable cancellation = generationCancellation.getAndSet(null);
            if (cancellation != null) {
                cancellation.run();
            }
        }
    }

    private void stopHeartbeat() {
        ScheduledFuture<?> current = heartbeat;
        if (current != null) {
            current.cancel(false);
        }
    }

    @Override
    public void close() {
        cancel();
    }
}
