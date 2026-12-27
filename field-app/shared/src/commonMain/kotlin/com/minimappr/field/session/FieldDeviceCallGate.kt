package com.minimappr.field.session

import kotlinx.atomicfu.atomic

private const val CLOSED_FLAG = 1 shl 30

/**
 * Lets calls into a native device overlap, and keeps the device until the
 * last of them has ended. The device locks itself where it must and does its
 * slow work (chirp search, resampling) outside that lock; one lock around
 * whole calls would make capture wait for that work and lose audio.
 *
 * [releaseDevice] runs once: in [close], or in the last call still running then.
 */
internal class FieldDeviceCallGate(private val releaseDevice: () -> Unit) {
    /** Calls in progress, plus [CLOSED_FLAG]. */
    private val state = atomic(0)

    val isClosed: Boolean get() = state.value and CLOSED_FLAG != 0

    /** Every true needs one [leave]. */
    fun tryEnter(): Boolean {
        while (true) {
            val seen = state.value
            if (seen and CLOSED_FLAG != 0) return false
            if (state.compareAndSet(seen, seen + 1)) return true
        }
    }

    fun leave() {
        if (state.decrementAndGet() == CLOSED_FLAG) releaseDevice()
    }

    /** False when it was closed already. Does not wait for calls in progress. */
    fun close(): Boolean {
        while (true) {
            val seen = state.value
            if (seen and CLOSED_FLAG != 0) return false
            if (!state.compareAndSet(seen, seen or CLOSED_FLAG)) continue
            if (seen == 0) releaseDevice()
            return true
        }
    }
}
