package io.teknek.reckoning.toolcallparser;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.teknek.reckoning.safetensors.prompt.ToolCall;
import java.util.List;
import org.junit.jupiter.api.Test;

class QwenToolCallParserIncrementalTest {

    @Test
    void parsesACompleteCallAcrossChunks() {
        IncrementalToolCallParser parser = new QwenToolCallParser().incremental();

        assertTrue(parser.accept("<tool_call>{\"name\":\"get_weather\",\"arguments\":").isEmpty());
        List<ToolCall> completed = parser.accept("{\"city\":\"Paris\"}}</tool_call>");

        assertEquals(1, completed.size());
        assertEquals("get_weather", completed.get(0).getName());
        assertEquals("Paris", completed.get(0).getParameters().get("city"));
        assertFalse(parser.hasIncompleteCall());
    }

    @Test
    void retainsMultipleCallsInOrder() {
        IncrementalToolCallParser parser = new QwenToolCallParser().incremental();

        List<ToolCall> completed = parser.accept(
                "<tool_call>{\"name\":\"first\",\"arguments\":{}}</tool_call>"
                        + "<tool_call>{\"name\":\"second\",\"arguments\":{}}</tool_call>");

        assertEquals(List.of("first", "second"), completed.stream().map(ToolCall::getName).toList());
        assertEquals(2, parser.calls().size());
    }

    @Test
    void reportsAnIncompleteCall() {
        IncrementalToolCallParser parser = new QwenToolCallParser().incremental();

        parser.accept("<tool_call>{\"name\":\"get_weather\",\"arguments\":{");

        assertTrue(parser.hasIncompleteCall());
    }
}
