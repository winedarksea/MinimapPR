package com.minimappr.field.ui

import com.minimappr.field.classify.FieldClassifierAvailability
import com.minimappr.field.classify.FieldClassifierStatus
import com.minimappr.field.session.FieldSessionStatus
import kotlin.math.roundToInt

private const val BASELINE_DISPLAY_DECIMALS = 2
private const val CHECK_MARK = "✓"

/** One "·"-separated piece of a status line; a problem is drawn in the error colour. */
data class StatusSegment(val text: String, val isProblem: Boolean = false)

/**
 * The Live screen's compact status strip: one line for the pair (partner,
 * clock, distance; omitted solo), one for BirdNET, and one for a session
 * failure if any. Problems are spelled out in plain words.
 */
fun liveStatusLines(session: FieldSessionStatus?, classifier: FieldClassifierStatus?, solo: Boolean): List<List<StatusSegment>> = buildList {
    // Before the service has built the session there is no role or peer yet:
    // say so, instead of a joiner's "Connecting to host" on the host's phone.
    if (!solo) add(if (session == null) listOf(StatusSegment("Starting session…")) else pairStatusSegments(session))
    add(classifierStatusSegments(classifier))
    // Cleared by the core once headroom has held above its recovery point.
    if (session?.micOnlyForThermal == true) add(listOf(StatusSegment("Phone too warm: not naming sounds until it cools", isProblem = true)))
    session?.failure?.let { add(listOf(StatusSegment("Stopped: $it", isProblem = true))) }
}

private fun pairStatusSegments(session: FieldSessionStatus?): List<StatusSegment> {
    val connected = (session?.transport?.connectedPeerCount ?: 0) > 0
    // A partner in the picture, or envelopes once received, means we had one.
    val hadPartner = session?.picture?.nodes?.any { !it.isSelf } == true || (session?.transport?.envelopesReceived ?: 0) > 0
    val partner = when {
        connected -> StatusSegment("Partner $CHECK_MARK")
        hadPartner -> StatusSegment("Partner lost", isProblem = true)
        session?.isHost == true -> StatusSegment("Waiting for a partner")
        else -> StatusSegment("Connecting to host")
    }
    val clock = if (session?.sync?.sessionClockAligned == true) StatusSegment("Clock $CHECK_MARK") else StatusSegment("Clock not aligned yet", isProblem = connected)
    val distance = session?.baselineMeters()?.let { StatusSegment("${it.formatDecimals(BASELINE_DISPLAY_DECIMALS)} m apart") }
        ?: StatusSegment("measuring distance")
    return listOf(partner, clock, distance)
}

/**
 * Chirp-ranged baseline: newest couple bearing's, else the island layout
 * (what a joiner has: only the host keeps live peer ranges), else the
 * host's live peer range.
 */
internal fun FieldSessionStatus.baselineMeters(): Double? =
    picture?.coupleBaselineM() ?: sync?.peers?.firstNotNullOfOrNull { it.rangeM }

private fun classifierStatusSegments(classifier: FieldClassifierStatus?): List<StatusSegment> {
    val modelMissing = StatusSegment("BirdNET model missing: sounds are detected but not named", isProblem = true)
    // No status yet means the worker has not started (service still coming up), not a missing model.
    if (classifier == null) return listOf(StatusSegment("BirdNET starting…"))
    val state = when (val availability = classifier.availability) {
        is FieldClassifierAvailability.Ready -> StatusSegment("BirdNET $CHECK_MARK")
        FieldClassifierAvailability.ModelPresentNotLoaded -> StatusSegment("BirdNET loads on the first sound")
        is FieldClassifierAvailability.ModelMissing -> return listOf(modelMissing)
        is FieldClassifierAvailability.LoadFailed -> return listOf(StatusSegment("BirdNET failed to load: ${availability.reason}", isProblem = true))
    }
    return listOfNotNull(
        state,
        classifier.meanInferenceMilliseconds?.let { StatusSegment("${it.roundToInt()} ms") },
        StatusSegment("${classifier.classifiedWindowCount} ${if (classifier.classifiedWindowCount == 1L) "window" else "windows"}"),
        // Shown only when non-zero, so the healthy line fits a 360 dp screen.
        classifier.droppedBusyWindowCount.takeIf { it > 0 }?.let { StatusSegment("$it dropped") },
    )
}
