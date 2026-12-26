package com.minimappr.field.ui.live

import com.minimappr.field.ffi.FieldPictureCall
import com.minimappr.field.ffi.FieldSessionPicture

/** What "newest" means for a list of calls. */
enum class LiveCallOrder {
    /** By when the sound was captured: a report that arrives late takes its earlier place. */
    CAPTURE_TIME,

    /** By the host's log. Alerts use it: a report that has just arrived is an event, however late it is. */
    RECEIVED,
}

/** One call with what orders it. */
internal data class LiveOrderedCall(
    val call: FieldPictureCall,
    /** Position in the host's log, the same on every phone. */
    val receivedIndex: Int,
    /** Onset, else the first window's start; null when this phone never could place the call on the session clock. */
    val captureSessionTimeNs: Long?,
)

/**
 * Every call, newest first. In [LiveCallOrder.CAPTURE_TIME] a call without a
 * time ranks with the latest capture known when it was received: a phone
 * whose clock is not synced yet still reaches the top, and the next timed
 * call replaces it. Without a session clock the order is as received.
 */
internal fun FieldSessionPicture.callsNewestFirst(order: LiveCallOrder, captureTimesNs: Map<ULong, Long>): List<LiveOrderedCall> {
    val received = calls.mapIndexed { index, call -> LiveOrderedCall(call, index, captureTimesNs[call.callId]) }
    if (order == LiveCallOrder.RECEIVED || sessionTimeNs == null) return received.asReversed()
    return received.newestFirstByCaptureTime { it.captureSessionTimeNs }
}

/** The capture-time order above, for any calls listed as received. */
internal fun <T> List<T>.newestFirstByCaptureTime(captureTimeNs: (T) -> Long?): List<T> {
    var latestCaptureNs = Long.MIN_VALUE
    val rankTimesNs = map { call -> captureTimeNs(call)?.also { latestCaptureNs = maxOf(latestCaptureNs, it) } ?: latestCaptureNs }
    return indices.sortedWith(compareByDescending<Int> { rankTimesNs[it] }.thenByDescending { it }).map(::get)
}
