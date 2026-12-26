package com.minimappr.field.heard

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.classify.FieldRegionalPicture
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.classify.sessionSpeciesNames
import com.minimappr.field.ffi.FieldPictureCall
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.ui.live.LiveHeadlineCall
import com.minimappr.field.ui.live.LiveSoundWhere
import com.minimappr.field.ui.live.namedBirdCall
import com.minimappr.field.ui.live.newestFirstByCaptureTime
import com.minimappr.field.ui.live.text
import kotlin.math.abs
import kotlinx.atomicfu.locks.SynchronizedObject
import kotlinx.atomicfu.locks.synchronized

private const val MILLISECONDS_PER_SECOND = 1_000.0
private const val NANOSECONDS_PER_SECOND = 1e9

/**
 * Collects one run's named bird calls from the pictures the run publishes,
 * because a picture keeps only the last 50 calls. The headline's own filter
 * decides what is a call here, so voices and unnamed sounds never get in.
 * One instance per run, owned by the foreground service: it goes on with the
 * screen locked. Safe from several threads.
 */
class HeardSessionCollector(
    private val configuration: HeardSessionConfiguration,
    private val liveViewConfiguration: FieldLiveViewConfiguration,
    private val startedAtUnixMs: Long,
) {
    private class CollectedCall(var named: LiveHeadlineCall, var windowCount: UInt, var capturedAtUnixMs: Long?)

    /** What a fold depends on; an unchanged picture must not be aged against a later wall clock. */
    private class FoldedInputs(val picture: FieldSessionPicture, val names: FieldSpeciesNameLookup, val regional: FieldRegionalPicture) {
        fun isSameAs(other: FoldedInputs?) = other != null && picture === other.picture && names === other.names && regional == other.regional
    }

    private val lock = SynchronizedObject()

    /** In the order the host logged them. */
    private val collected = ArrayDeque<CollectedCall>()
    private var stillInPicture = emptyMap<ULong, CollectedCall>()
    private var leftOutStillInPicture = emptySet<ULong>()
    private var leftOutCallCount = 0
    private var lastFolded: FoldedInputs? = null
    private var finished = false

    fun absorb(status: FieldServiceStatus, nowUnixMs: Long) = synchronized(lock) { if (!finished) fold(status, nowUnixMs) }

    /** Ends the collection with the run's last [status]; null when the run never got as far as a picture. */
    fun finish(status: FieldServiceStatus, nowUnixMs: Long): HeardSession? = synchronized(lock) {
        if (!finished) fold(status, nowUnixMs)
        finished = true
        if (lastFolded == null) return@synchronized null
        HeardSession(
            startedAtUnixMs = startedAtUnixMs,
            endedAtUnixMs = nowUnixMs,
            calls = collected.newestFirstByCaptureTime { it.named.captureSessionTimeNs }.map { it.toHeardCall() },
            leftOutCallCount = leftOutCallCount,
        )
    }

    private fun fold(status: FieldServiceStatus, nowUnixMs: Long) {
        val session = status.session ?: return
        val picture = session.picture ?: return
        val inputs = FoldedInputs(picture, status.speciesNames, status.regional)
        if (inputs.isSameAs(lastFolded)) return
        lastFolded = inputs
        val names = status.sessionSpeciesNames()
        val listed = mutableMapOf<ULong, CollectedCall>()
        for (call in picture.calls) {
            if (call.callId in leftOutStillInPicture) continue
            val named = picture.namedBirdCall(call, session.callCaptureTimesNs[call.callId], names, liveViewConfiguration, status.regional)
            val known = stillInPicture[call.callId]?.takeIf { it.isStill(call, named) }
            when {
                // A better window can turn a bird into a voice while the call is listed.
                named == null -> known?.let(collected::remove)
                known != null -> listed[call.callId] = known.apply { update(call, named, nowUnixMs) }
                else -> listed[call.callId] = CollectedCall(named, call.detectionCount, named.capturedAtUnixMs(nowUnixMs)).also(collected::addLast)
            }
        }
        val pictureCallIds = picture.calls.mapTo(HashSet()) { it.callId }
        val leftOut = leaveOutOldest()
        leftOutStillInPicture = leftOutStillInPicture.filterTo(HashSet()) { it in pictureCallIds } + listed.filterValues { it in leftOut }.keys
        stillInPicture = listed - leftOutStillInPicture
    }

    private fun leaveOutOldest(): Set<CollectedCall> {
        val leftOut = HashSet<CollectedCall>()
        while (collected.size > configuration.maximumCallCount) leftOut += collected.removeFirst()
        leftOutCallCount += leftOut.size
        return leftOut
    }

    /** Windows are only ever added to a call, so fewer means the log was rewritten and the id may be another call's now. */
    private fun CollectedCall.isStill(call: FieldPictureCall, now: LiveHeadlineCall?): Boolean {
        if (call.detectionCount >= windowCount) return true
        val before = named.captureSessionTimeNs ?: return false
        val after = now?.captureSessionTimeNs ?: return false
        return now.labelId == named.labelId && abs(after - before) / NANOSECONDS_PER_SECOND <= configuration.rewrittenCallMaximumTimeShiftSeconds
    }

    /** A bearing or time the picture no longer carries stays: it was this call's. */
    private fun CollectedCall.update(call: FieldPictureCall, now: LiveHeadlineCall, nowUnixMs: Long) {
        val before = named
        named = now.copy(
            captureSessionTimeNs = now.captureSessionTimeNs ?: before.captureSessionTimeNs,
            bearingText = now.bearingText ?: before.bearingText,
            bearingFitsEitherSide = if (now.bearingText != null) now.bearingFitsEitherSide else before.bearingFitsEitherSide,
        )
        windowCount = call.detectionCount
        capturedAtUnixMs = now.capturedAtUnixMs(nowUnixMs) ?: capturedAtUnixMs
    }

    private fun LiveHeadlineCall.capturedAtUnixMs(nowUnixMs: Long): Long? = ageSeconds?.let { nowUnixMs - (it * MILLISECONDS_PER_SECOND).toLong() }

    private fun CollectedCall.toHeardCall() = HeardCall(
        commonName = named.commonName,
        capturedAtUnixMs = capturedAtUnixMs,
        whereText = (named.bearingText?.let { LiveSoundWhere.Direction(it, named.bearingFitsEitherSide) } ?: LiveSoundWhere.HeardNearby(named.heardBy)).text(),
        regionalMark = named.regionalMark,
    )
}
