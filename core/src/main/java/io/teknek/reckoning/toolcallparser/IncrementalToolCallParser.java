package io.teknek.reckoning.toolcallparser;

import io.teknek.reckoning.safetensors.prompt.ToolCall;
import java.util.List;

/** Stateful parser for tool-call regions arriving in separate token chunks. */
public interface IncrementalToolCallParser {

    /** Consumes a decoded output chunk and returns calls completed by that chunk. */
    List<ToolCall> accept(String chunk);

    /** Returns every completed call in stream order. */
    List<ToolCall> calls();

    /** Returns true when a tool-call region opened but has not closed. */
    boolean hasIncompleteCall();
}
