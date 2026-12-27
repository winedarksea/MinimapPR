package com.minimappr.field.session

import com.minimappr.field.ffi.FieldPictureCall
import com.minimappr.field.ffi.FieldPictureDetection
import com.minimappr.field.ffi.FieldSessionPicture

/**
 * When each call of a session was captured, kept while the call is listed.
 *
 * A call's time is its onset, else its earliest window's start. The picture
 * keeps windows for less long than calls, and an onset loses its session
 * time when its clock epoch ends, so a time once known can vanish from the
 * picture. Without this memory an old call would then look like one that
 * was never timed. One instance per session; not thread-safe.
 */
class FieldCallCaptureTimeMemory {
    private var rememberedByCallId = emptyMap<ULong, RememberedCapture>()

    /** The capture time of every call in [picture] that has or had one. Calls that left the picture are forgotten. */
    fun remember(picture: FieldSessionPicture): Map<ULong, Long> {
        val timedWindowsByCallId = picture.recentDetections.filter { it.callId != null && it.sessionTimeNs != null }.groupBy { it.callId }
        rememberedByCallId = picture.calls.mapNotNull { call ->
            // Windows are only ever added to a call: fewer means a rewritten log reused the id for another call.
            val remembered = rememberedByCallId[call.callId]?.takeIf { it.windowCount <= call.detectionCount }
            captureOf(call, timedWindowsByCallId[call.callId].orEmpty(), remembered)?.let { call.callId to it }
        }.toMap()
        return rememberedByCallId.mapValues { (_, capture) -> capture.sessionTimeNs }
    }

    private fun captureOf(call: FieldPictureCall, timedWindows: List<FieldPictureDetection>, remembered: RememberedCapture?): RememberedCapture? {
        call.onsetSessionTimeNs?.let { return RememberedCapture(it, firstWindow = null, call.detectionCount) }
        val kept = remembered?.copy(windowCount = call.detectionCount)
        // An onset is the better time: a window starts up to its own length earlier.
        if (kept != null && kept.firstWindow == null) return kept
        val firstListed = timedWindows.minByOrNull { it.sessionTimeNs ?: Long.MAX_VALUE } ?: return kept
        val listedNs = firstListed.sessionTimeNs ?: return kept
        // While the remembered window is listed its fresh time wins, so clock refits are followed.
        val rememberedWindowIsGone = kept != null && timedWindows.none { it.windowKey() == kept.firstWindow }
        if (kept != null && rememberedWindowIsGone && kept.sessionTimeNs <= listedNs) return kept
        return RememberedCapture(listedNs, firstListed.windowKey(), call.detectionCount)
    }

    private data class RememberedCapture(
        val sessionTimeNs: Long,
        /** The window the time came from; null when it is an onset. */
        val firstWindow: WindowKey?,
        val windowCount: UInt,
    )

    private data class WindowKey(val nodeId: UInt, val localSequence: ULong)

    private fun FieldPictureDetection.windowKey() = WindowKey(nodeId, localSequence)
}

/** The capture times this picture alone can give; a session's own are in `FieldSessionStatus.callCaptureTimesNs`. */
fun FieldSessionPicture.callCaptureTimesNs(): Map<ULong, Long> = FieldCallCaptureTimeMemory().remember(this)
