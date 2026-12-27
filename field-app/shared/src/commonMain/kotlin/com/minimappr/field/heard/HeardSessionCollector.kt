package com.minimappr.field.heard

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.classify.FieldRegionalMark
import com.minimappr.field.classify.FieldRegionalPicture
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.classify.sessionSpeciesNames
import com.minimappr.field.ffi.FieldPictureCall
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.node.FieldCaptureServiceState
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.ui.live.LiveHeadlineCall
import com.minimappr.field.ui.live.LiveSoundWhere
import com.minimappr.field.ui.live.headlineSoundCategories
import com.minimappr.field.ui.live.namedCall
import com.minimappr.field.ui.live.newestFirstByCaptureTime
import com.minimappr.field.ui.live.text
import kotlin.math.abs
import kotlinx.atomicfu.locks.SynchronizedObject
import kotlinx.atomicfu.locks.synchronized

private const val MILLISECONDS_PER_SECOND = 1_000.0
private const val NANOSECONDS_PER_SECOND = 1e9

/**
 * Collects one run's named calls from the pictures the run publishes,
 * because a picture keeps only the last 50 calls. The headline's own filter
 * decides what is a call here, so voices, unnamed sounds
 * and kinds the session does not report never get in.
 * One instance per run, owned by the foreground service: it goes on with the
 * screen locked. Safe from several threads.
 */
class HeardSessionCollector(
    private val configuration: HeardSessionConfiguration,
    private val liveViewConfiguration: FieldLiveViewConfiguration,
    private val startedAtUnixMs: Long,
) {
    private class CollectedCall(var named: LiveHeadlineCall, var windowCount: UInt, var capturedAtUnixMs: Long?)

    /** Dropped at the limit, with the windows it had then. */
    private class LeftOutCall(val wasUncertain: Boolean, val windowCount: UInt, val category: FieldReportableSoundCategory)

    /** What a fold depends on; an unchanged picture must not be aged against a later wall clock. */
    private class FoldedInputs(
        val picture: FieldSessionPicture,
        val names: FieldSpeciesNameLookup,
        val regional: FieldRegionalPicture,
        val soundCategories: Set<FieldReportableSoundCategory>,
    ) {
        fun isSameAs(other: FoldedInputs?) = other != null && picture === other.picture && names === other.names &&
            regional == other.regional && soundCategories == other.soundCategories
    }

    private val lock = SynchronizedObject()

    /** In the order the host logged them. */
    private val collected = ArrayDeque<CollectedCall>()

    /**
     * Ids are kept for the whole run: a call that left the picture comes back
     * when the host's log is folded again. [collectedByCallId] is no longer
     * than [collected]; the others grow by an id (about 80 bytes) per call,
     * so about 1 MB in a night of 12,000 calls.
     */
    private val collectedByCallId = HashMap<ULong, CollectedCall>()
    private val leftOutCalls = HashMap<ULong, LeftOutCall>()

    /** Voices, unnamed sounds and everything else not listed, with the windows they had. */
    private val unlistedWindowCounts = HashMap<ULong, UInt>()

    /** Left out, but their id is a later call's by now. */
    private val leftOutCallsWithoutId = mutableListOf<LeftOutCall>()
    private var lastFolded: FoldedInputs? = null
    private var finished = false
    private var gotAsFarAsLive = false

    /**
     * Tells how far the start has got: a start that is cancelled or fails has
     * no list to show unless something was heard. Idle counts only for solo;
     * a session is Idle again as soon as it is stopped.
     */
    fun follow(serviceState: FieldCaptureServiceState, mode: FieldServiceMode?, entryState: SessionEntryState) = synchronized(lock) {
        if (finished || serviceState != FieldCaptureServiceState.RUNNING) return@synchronized
        gotAsFarAsLive = gotAsFarAsLive || when (entryState) {
            is SessionEntryState.HostingWifi, is SessionEntryState.HostingCellular, is SessionEntryState.Joined -> true
            SessionEntryState.Idle -> mode == FieldServiceMode.CAPTURE
            is SessionEntryState.Preparing, is SessionEntryState.Failed -> false
        }
    }

    fun absorb(status: FieldServiceStatus, nowUnixMs: Long) = synchronized(lock) { if (!finished) fold(status, nowUnixMs) }

    /** Ends the collection with the run's last [status]; null when nothing was heard and the run never got as far as Live. */
    fun finish(status: FieldServiceStatus, nowUnixMs: Long): HeardSession? = synchronized(lock) {
        if (!finished) fold(status, nowUnixMs)
        finished = true
        if (lastFolded == null || (!gotAsFarAsLive && collected.isEmpty())) return@synchronized null
        HeardSession(
            startedAtUnixMs = startedAtUnixMs,
            endedAtUnixMs = nowUnixMs,
            calls = collected.newestFirstByCaptureTime { it.named.captureSessionTimeNs }.map { it.toHeardCall() },
            leftOutCallCount = leftOutCalls.size + leftOutCallsWithoutId.size,
            countsOtherSoundsThanBirds = (collected.map { it.named.category } + (leftOutCalls.values + leftOutCallsWithoutId).map { it.category })
                .any { it != FieldReportableSoundCategory.BIRDS },
        )
    }

    private fun fold(status: FieldServiceStatus, nowUnixMs: Long) {
        val session = status.session ?: return
        val picture = session.picture ?: return
        val categories = status.headlineSoundCategories()
        val inputs = FoldedInputs(picture, status.speciesNames, status.regional, categories)
        if (inputs.isSameAs(lastFolded)) return
        lastFolded = inputs
        val names = status.sessionSpeciesNames()
        for ((index, call) in picture.calls.withIndex()) {
            val named = picture.namedCall(call, session.callCaptureTimesNs[call.callId], names, liveViewConfiguration, status.regional, categories)
            if (staysLeftOut(call, named)) continue
            if (named == null) takeOff(call) else list(call, named, picture.calls.drop(index + 1), nowUnixMs)
        }
        leaveOutOldest()
    }

    /**
     * A left-out call counts as named until a record at least as full says it
     * is not, and one left out for being uncertain comes in once it is
     * certain. False also for a call that was not left out.
     */
    private fun staysLeftOut(call: FieldPictureCall, named: LiveHeadlineCall?): Boolean {
        val leftOut = leftOutCalls[call.callId] ?: return false
        if (call.detectionCount < leftOut.windowCount) return true
        if (named != null && (!leftOut.wasUncertain || named.regionalMark == FieldRegionalMark.UNCERTAIN)) {
            leftOutCalls[call.callId] = LeftOutCall(leftOut.wasUncertain, call.detectionCount, named.category)
            return true
        }
        leftOutCalls.remove(call.callId)
        return false
    }

    /** A better window can turn a bird into a voice at any time; a thinner record of the call can not. */
    private fun takeOff(call: FieldPictureCall) {
        if (collectedByCallId[call.callId]?.hasLostDetail(call) == true) return
        collectedByCallId.remove(call.callId)?.let(collected::remove)
        unlistedWindowCounts[call.callId] = maxOf(call.detectionCount, unlistedWindowCounts[call.callId] ?: 0u)
    }

    private fun list(call: FieldPictureCall, named: LiveHeadlineCall, laterInPicture: List<FieldPictureCall>, nowUnixMs: Long) {
        val known = collectedByCallId[call.callId]
        when {
            known != null && !known.hasLostDetail(call) -> known.update(call, named, nowUnixMs)
            known != null && known.isSameSound(named) -> known.addFromPoorerRecord(named)
            // Known as a voice or unnamed from more windows than these.
            known == null && call.detectionCount < (unlistedWindowCounts[call.callId] ?: 0u) -> Unit
            else -> {
                unlistedWindowCounts.remove(call.callId)
                val fresh = CollectedCall(named, call.detectionCount, named.capturedAtUnixMs(nowUnixMs))
                collectedByCallId[call.callId] = fresh
                insertInLoggedOrder(fresh, laterInPicture)
            }
        }
    }

    /**
     * Before the calls logged after it, which a call that comes back may find
     * already listed. The host numbers calls in the order it opens them.
     */
    private fun insertInLoggedOrder(fresh: CollectedCall, laterInPicture: List<FieldPictureCall>) {
        val successor = laterInPicture.firstNotNullOfOrNull { later -> collectedByCallId[later.callId].takeIf { later.callId > fresh.named.callId } }
        if (successor == null) collected.addLast(fresh) else collected.add(collected.indexOf(successor), fresh)
    }

    /** Uncertain ones first, so that many of them push no certain bird off the list. */
    private fun leaveOutOldest() {
        while (collected.size > configuration.maximumCallCount) {
            val oldestUncertain = collected.indexOfFirst { it.named.regionalMark == FieldRegionalMark.UNCERTAIN }
            val leftOut = collected.removeAt(maxOf(oldestUncertain, 0))
            // An id two hosts gave out belongs to the later call.
            val callId = leftOut.named.callId
            val record = LeftOutCall(wasUncertain = oldestUncertain >= 0, leftOut.windowCount, leftOut.named.category)
            if (collectedByCallId[callId] === leftOut) {
                collectedByCallId.remove(callId)
                leftOutCalls[callId] = record
            } else {
                leftOutCallsWithoutId += record
            }
        }
    }

    /**
     * Within one log a call only ever gains windows, phones and score. Less
     * means the picture had dropped the call and a late report made it anew
     * from that report alone, or two hosts gave the id to two calls
     * ([isSameSound]).
     */
    private fun CollectedCall.hasLostDetail(call: FieldPictureCall): Boolean =
        call.detectionCount < windowCount ||
            !call.heardByNodeIds.containsAll(named.heardByNodeIds) ||
            (call.labelId == named.labelId && (call.bestScore ?: 0f) < (named.score ?: 0f))

    private fun CollectedCall.isSameSound(now: LiveHeadlineCall): Boolean {
        val before = named.captureSessionTimeNs ?: return true
        val after = now.captureSessionTimeNs ?: return true
        return abs(after - before) / NANOSECONDS_PER_SECOND <= configuration.sameCallMaximumTimeShiftSeconds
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

    /** Only what the fuller record cannot know: another phone that heard the call, and a direction it had none of. */
    private fun CollectedCall.addFromPoorerRecord(now: LiveHeadlineCall) {
        val heardBy = (named.heardByNodeIds.zip(named.heardBy) + now.heardByNodeIds.zip(now.heardBy)).distinctBy { it.first }.sortedBy { it.first }
        named = named.copy(
            heardByNodeIds = heardBy.map { it.first },
            heardBy = heardBy.map { it.second },
            bearingText = named.bearingText ?: now.bearingText,
            bearingFitsEitherSide = if (named.bearingText != null) named.bearingFitsEitherSide else now.bearingFitsEitherSide,
        )
    }

    private fun LiveHeadlineCall.capturedAtUnixMs(nowUnixMs: Long): Long? = ageSeconds?.let { nowUnixMs - (it * MILLISECONDS_PER_SECOND).toLong() }

    private fun CollectedCall.toHeardCall() = HeardCall(
        commonName = named.commonName,
        capturedAtUnixMs = capturedAtUnixMs,
        whereText = (named.bearingText?.let { LiveSoundWhere.Direction(it, named.bearingFitsEitherSide) } ?: LiveSoundWhere.HeardNearby(named.heardBy)).text(),
        regionalMark = named.regionalMark,
    )
}
