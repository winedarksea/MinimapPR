package com.minimappr.field.session

import com.minimappr.field.ffi.FieldClassificationWindow

/**
 * Where [FieldSessionController] sends on-duty classification windows. The
 * platform-neutral controller cannot own a thread, so the jvmCommon
 * `FieldSessionClassifierBridge` implements this with the one-thread worker.
 */
interface FieldClassificationWindowSink {
    /**
     * Called on the capture thread. Must not block: drop the window if busy.
     * [pcmProvider] returns the window as 32 kHz float PCM; call it only for
     * an accepted window and only off the capture thread (it copies,
     * resamples and decodes 3 s of audio). It may throw (window evicted,
     * session closed).
     */
    fun offerClassificationWindow(window: FieldClassificationWindow, pcmProvider: () -> FloatArray)
}
