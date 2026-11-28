package com.minimappr.field.classify

/**
 * Chain-runtime constants beyond BirdNET's `FieldClassifierConfiguration`
 * (which keeps the BirdNET window, thread count and stop timeout).
 */
data class FieldClassifierChainConfiguration(
    /** YAMNet's model rate; Rust resamples the window to it. */
    val yamnetInputSampleRateHz: Int = 16_000,
    /** The same 3 s window as BirdNET, at 16 kHz. */
    val yamnetWindowSampleCount: Int = 48_000,
    /** YAMNet classes kept per window before the member gate picks detections. */
    val rankedSoundEventCount: Int = 5,
)
