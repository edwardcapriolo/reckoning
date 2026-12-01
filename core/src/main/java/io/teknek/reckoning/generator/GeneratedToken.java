package io.teknek.reckoning.generator;

/** A token emitted by the side-by-side streaming generation API. */
public record GeneratedToken(int token, String text) {
}
