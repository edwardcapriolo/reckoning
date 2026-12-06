package io.teknek.nativeall;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertTrue;

class NativeAllRegisterTest {
    @Test
    void reportsRegistered() {
        assertTrue(NativeAllRegister.registered());
    }
}
