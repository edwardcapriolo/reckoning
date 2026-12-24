package io.teknek.reckoning.tensor2;

/** Equivalent Panama broadcast traversal implementations selected by DIT. */
enum BroadcastMultiplyStrategy {
    /** Reconstructs broadcast coordinates for each output row. */
    COORDINATE,
    /** Advances storage offsets with an odometer across outer dimensions. */
    OFFSET
}
