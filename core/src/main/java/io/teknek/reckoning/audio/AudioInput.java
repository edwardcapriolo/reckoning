package io.teknek.reckoning.audio;

import io.teknek.reckoning.tensor2.TensorRef;

import java.util.Optional;

public class AudioInput {
    TensorRef samples;
    int sampleRate; //16000
    /* 1 means valid audio. 0 means padding introduced only to make batch shapes equal. */
    Optional<TensorRef> mask;
}
