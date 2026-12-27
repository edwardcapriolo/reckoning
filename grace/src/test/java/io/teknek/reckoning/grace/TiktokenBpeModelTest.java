package io.teknek.reckoning.grace;

import org.junit.jupiter.api.Test;

import java.io.StringReader;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;

class TiktokenBpeModelTest {
    @Test
    void mergesRawUtf8BytesUsingRankOrder() throws Exception {
        TiktokenBpeModel model = TiktokenBpeModel.load(new StringReader("""
                YQ== 0
                Yg== 1
                YWJ 3
                Yw== 4
                """), text -> List.of(text));

        assertEquals(List.of(3, 4), model.encode("abc"));
        assertEquals("abc", model.decode(List.of(3, 4)));
    }

    @Test
    void ranksUnicodeAsItsUtf8BytesRatherThanJavaCodePoints() throws Exception {
        TiktokenBpeModel model = TiktokenBpeModel.load(new StringReader("""
                wA== 0
                qQ== 1
                w6k= 2
                """), text -> List.of(text));

        assertEquals(List.of(2), model.encode("é"));
        assertEquals("é", model.decode(List.of(2)));
    }

    @Test
    void qwenRegexSeparatesNumbersAndWords() {
        List<String> pieces = new Qwen4TiktokenPreTokenizer().split("abc123 def");

        assertEquals(List.of("abc", "1", "2", "3", " def"), pieces);
    }
}
