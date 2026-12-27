package com.minimappr.field.ui.live

import com.minimappr.field.classify.FieldChainMemberClassifierStatus
import com.minimappr.field.classify.FieldClassifierAvailability
import com.minimappr.field.classify.FieldClassifierStatus
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.session.FieldSessionStatus
import com.minimappr.field.ui.FieldChainMemberNouns
import com.minimappr.field.ui.phoneName
import com.minimappr.field.ui.theme.FieldStatusTone

/** One phone in the session details, with its sync dot. */
data class LiveHeaderPhone(val nodeId: UInt, val displayName: String, val isSelf: Boolean, val isSynced: Boolean) {
    val syncTone: FieldStatusTone get() = if (isSynced) FieldStatusTone.OK else FieldStatusTone.WARNING
    val syncDescription: String get() = if (isSynced) LiveUserFacingText.phoneSynced(displayName) else LiveUserFacingText.phoneNotSynced(displayName)
}

enum class LiveProblemKind { PHONE_WARM, MODEL_MISSING, MODEL_FAILED, SPEAKER_MUTED, PARTNER_SPEAKER_MUTED, CONNECTION_LOST, BROWSER_CONNECTED, SESSION_STOPPED }

/**
 * A problem chip under the status line: short label, tone, and a kind for
 * tests and actions. [chainMemberId] names the model for MODEL_MISSING /
 * MODEL_FAILED (one chip per chain member), null otherwise.
 */
data class LiveProblemChip(val kind: LiveProblemKind, val label: String, val tone: FieldStatusTone, val chainMemberId: String? = null)

/**
 * Role and transport. The transport comes from the sync status's
 * `transport_unsealed` (true only on the local-network transport).
 */
internal fun liveSessionTitle(session: FieldSessionStatus?): String {
    if (session == null) return LiveUserFacingText.STARTING_TITLE
    val picture = session.picture
    val hostNodeId = picture?.hostNodeId
    val role = when {
        session.isHost -> LiveUserFacingText.HOSTING_ROLE
        picture != null && hostNodeId != null -> LiveUserFacingText.joinedRole(picture.phoneName(hostNodeId))
        else -> LiveUserFacingText.JOINING_ROLE
    }
    val transport = session.sync?.transportUnsealed?.let { unsealed ->
        if (unsealed) LiveUserFacingText.WIFI_TRANSPORT else LiveUserFacingText.CELLULAR_TRANSPORT
    }
    return if (transport == null) role else role + LiveUserFacingText.TRANSPORT_SEPARATOR + transport
}

/**
 * This phone first, then the others by node id. Synced = placed in the
 * scene's frame and in its island's current clock model (solo counts as
 * synced): a phone drawn from an old layout or bearing with a dropped clock
 * is not synced.
 */
internal fun liveHeaderPhones(picture: FieldSessionPicture?, scene: LiveSceneModel, solo: Boolean): List<LiveHeaderPhone> {
    if (picture == null) return listOf(LiveHeaderPhone(0u, LiveUserFacingText.THIS_PHONE, isSelf = true, isSynced = solo))
    val placedNodeIds = scene.phones.map { it.nodeId }.toSet()
    val selfPlaced = solo || scene.syncedPhoneCount >= 2
    return picture.nodes
        .sortedWith(compareBy({ it.nodeId != picture.ownNodeId }, { it.nodeId }))
        .map { node ->
            val isSelf = node.nodeId == picture.ownNodeId
            val placed = if (isSelf) selfPlaced else node.nodeId in placedNodeIds
            LiveHeaderPhone(node.nodeId, picture.phoneName(node.nodeId), isSelf, placed && (solo || node.clockSynced))
        }
}

/**
 * What this session can tell about where sounds are, by placed phone count: 1 "Listening" (plus what
 * it is waiting for), 2 directions, 3+ "ready to locate" only while every
 * clock is synced and the layout is fresh and not in a line. The reasons
 * are in [liveStatusDetails], never inferred from the phone count alone.
 * The layout keeps phones that left, so only connected ones count.
 */
internal fun liveStatusLine(
    session: FieldSessionStatus?,
    scene: LiveSceneModel,
    solo: Boolean,
    statusConfiguration: LiveStatusConfiguration = LiveStatusConfiguration(),
): String {
    if (solo) return LiveUserFacingText.ONE_PHONE_CANNOT_LOCATE
    val picture = session?.picture ?: return LiveUserFacingText.STARTING_SESSION
    val connectedPeerCount = session.transport.connectedPeerCount
    if (connectedPeerCount == 0) return if (session.isHost) LiveUserFacingText.WAITING_FOR_PHONES else LiveUserFacingText.CONNECTING_TO_HOST
    // A joiner is connected to its host only: which other phones are there, it cannot tell.
    val placed = if (session.isHost) minOf(scene.syncedPhoneCount, connectedPeerCount + 1) else scene.syncedPhoneCount
    if (placed >= 3) {
        val ready = picture.clockHealth().allSynced && picture.geometryState(statusConfiguration) is LiveGeometryState.Usable
        return if (ready) LiveUserFacingText.phonesReadyToLocate(placed) else LiveUserFacingText.phonesPlacedNotReadyToLocate(placed)
    }
    if (placed == 2) return LiveUserFacingText.TWO_PHONES_PLACED
    val otherPhoneCount = if (session.isHost) connectedPeerCount else picture.nodes.count { it.nodeId != picture.ownNodeId }.coerceAtLeast(1)
    return LiveUserFacingText.syncingWithOtherPhones(otherPhoneCount)
}

/** Problems spelled out as chips; none while healthy. */
internal fun liveProblemChips(session: FieldSessionStatus?, classifier: FieldClassifierStatus?, solo: Boolean): List<LiveProblemChip> = buildList {
    // Cleared by the core once headroom has held above its recovery point.
    if (session?.micOnlyForThermal == true) add(LiveProblemChip(LiveProblemKind.PHONE_WARM, LiveUserFacingText.PHONE_WARM, FieldStatusTone.WARNING))
    // No classifier status yet means the worker has not started, not a missing model.
    classifier?.members.orEmpty().forEach { member -> addModelProblem(member) }
    if (session != null && !solo) addSessionProblems(session)
}

/** One chip per chain member whose model is missing or failed, named for that member (not the first plan member). */
private fun MutableList<LiveProblemChip>.addModelProblem(member: FieldChainMemberClassifierStatus) {
    val noun = FieldChainMemberNouns.nounFor(member.memberId)
    when (member.availability) {
        is FieldClassifierAvailability.ModelMissing ->
            add(LiveProblemChip(LiveProblemKind.MODEL_MISSING, LiveUserFacingText.modelMissing(noun), FieldStatusTone.PROBLEM, member.memberId))
        is FieldClassifierAvailability.LoadFailed ->
            add(LiveProblemChip(LiveProblemKind.MODEL_FAILED, LiveUserFacingText.modelFailedToLoad(noun), FieldStatusTone.PROBLEM, member.memberId))
        else -> Unit
    }
}

private fun MutableList<LiveProblemChip>.addSessionProblems(session: FieldSessionStatus) {
    val sync = session.sync
    val picture = session.picture
    val ownNodeId = picture?.ownNodeId ?: sync?.nodeId
    val mutedNodeIds = sync?.mutedNodeIds.orEmpty()
    // Joiners learn their own inaudible chirp from their round; the host also lists every muted emitter.
    if (sync?.lastLocalRound?.ownChirpInaudible == true || (ownNodeId != null && ownNodeId in mutedNodeIds)) {
        add(LiveProblemChip(LiveProblemKind.SPEAKER_MUTED, LiveUserFacingText.SPEAKER_MUTED, FieldStatusTone.WARNING))
    }
    mutedNodeIds.filter { it != ownNodeId }.forEach { nodeId ->
        val name = picture?.phoneName(nodeId) ?: LiveUserFacingText.PARTNER_FALLBACK_NAME
        add(LiveProblemChip(LiveProblemKind.PARTNER_SPEAKER_MUTED, LiveUserFacingText.partnerSpeakerMuted(name), FieldStatusTone.WARNING))
    }
    // A partner in the picture, or envelopes once received, means we had one.
    val hadPartner = picture?.nodes?.any { !it.isSelf } == true || session.transport.envelopesReceived > 0
    if (hadPartner && session.transport.connectedPeerCount == 0) add(LiveProblemChip(LiveProblemKind.CONNECTION_LOST, LiveUserFacingText.CONNECTION_LOST, FieldStatusTone.PROBLEM))
    val browserCount = session.transport.connectedBrowserCount
    if (browserCount > 0) add(LiveProblemChip(LiveProblemKind.BROWSER_CONNECTED, LiveUserFacingText.noSoundsSharedWithBrowsers(browserCount), FieldStatusTone.WARNING))
    session.failure?.let { add(LiveProblemChip(LiveProblemKind.SESSION_STOPPED, LiveUserFacingText.sessionStopped(it), FieldStatusTone.PROBLEM)) }
}
