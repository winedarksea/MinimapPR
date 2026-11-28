package com.minimappr.field.ui.live

import com.minimappr.field.classify.FieldClassifierAvailability
import com.minimappr.field.classify.FieldClassifierStatus
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.session.FieldSessionStatus
import com.minimappr.field.ui.phoneName
import com.minimappr.field.ui.theme.FieldStatusTone

/** One phone in the Live header, with its sync dot. */
data class LiveHeaderPhone(val nodeId: UInt, val displayName: String, val isSelf: Boolean, val isSynced: Boolean) {
    val syncTone: FieldStatusTone get() = if (isSynced) FieldStatusTone.OK else FieldStatusTone.WARNING
    val syncDescription: String get() = if (isSynced) "$displayName synced" else "$displayName not synced yet"
}

/** "Hosting · Wi-Fi" and the phones of the session. */
data class LiveHeaderModel(val title: String, val phones: List<LiveHeaderPhone>)

enum class LiveProblemKind { PHONE_WARM, MODEL_MISSING, MODEL_FAILED, SPEAKER_MUTED, PARTNER_SPEAKER_MUTED, CONNECTION_LOST, SESSION_STOPPED }

/** A problem chip under the status line: short label, tone, and a kind for tests and actions. */
data class LiveProblemChip(val kind: LiveProblemKind, val label: String, val tone: FieldStatusTone)

private const val TRANSPORT_SEPARATOR = " · "

/**
 * Role and transport. The transport comes from the sync status's
 * `transport_unsealed` (true only on the local-network transport).
 */
internal fun liveHeaderTitle(session: FieldSessionStatus?, solo: Boolean): String {
    if (solo) return "Listening solo"
    if (session == null) return "Starting…"
    val picture = session.picture
    val hostNodeId = picture?.hostNodeId
    val role = when {
        session.isHost -> "Hosting"
        picture != null && hostNodeId != null -> "Joined ${picture.phoneName(hostNodeId)}"
        else -> "Joining"
    }
    val transport = session.sync?.transportUnsealed?.let { unsealed -> if (unsealed) "Wi-Fi" else "Cellular" }
    return if (transport == null) role else role + TRANSPORT_SEPARATOR + transport
}

/** This phone first, then the others by node id; synced = placed in the scene's frame (solo counts as synced). */
internal fun liveHeaderPhones(picture: FieldSessionPicture?, scene: LiveSceneModel, solo: Boolean): List<LiveHeaderPhone> {
    if (picture == null) return listOf(LiveHeaderPhone(0u, "this phone", isSelf = true, isSynced = solo))
    val placedNodeIds = scene.phones.map { it.nodeId }.toSet()
    val selfSynced = solo || scene.syncedPhoneCount >= 2
    return picture.nodes
        .sortedWith(compareBy({ it.nodeId != picture.ownNodeId }, { it.nodeId }))
        .map { node ->
            val isSelf = node.nodeId == picture.ownNodeId
            LiveHeaderPhone(node.nodeId, picture.phoneName(node.nodeId), isSelf, if (isSelf) selfSynced else node.nodeId in placedNodeIds)
        }
}

/**
 * The one plain status line, following the synced phone count:
 * 1 "Listening" (plus what it is waiting for in a session), 2 directions,
 * 3+ pinpointing.
 */
internal fun liveStatusLine(session: FieldSessionStatus?, scene: LiveSceneModel, solo: Boolean): String {
    if (solo) return "Listening"
    val picture = session?.picture ?: return "Starting session…"
    val synced = scene.syncedPhoneCount
    if (synced >= 3) return "$synced phones synced — pinpointing."
    if (synced == 2) return "2 phones synced — showing directions. Add a third to pinpoint."
    val otherPhoneCount = picture.nodes.count { it.nodeId != picture.ownNodeId }
    return when {
        otherPhoneCount > 0 -> "Listening. Syncing with $otherPhoneCount other ${if (otherPhoneCount == 1) "phone" else "phones"}…"
        session.isHost -> "Listening. Waiting for phones to join."
        else -> "Listening. Connecting to the host…"
    }
}

/** Problems spelled out as chips; none while healthy. */
internal fun liveProblemChips(session: FieldSessionStatus?, classifier: FieldClassifierStatus?, solo: Boolean): List<LiveProblemChip> = buildList {
    // Cleared by the core once headroom has held above its recovery point.
    if (session?.micOnlyForThermal == true) add(LiveProblemChip(LiveProblemKind.PHONE_WARM, "Phone warm: not naming sounds", FieldStatusTone.WARNING))
    // No classifier status yet means the worker has not started, not a missing model.
    when (val availability = classifier?.availability) {
        is FieldClassifierAvailability.ModelMissing -> add(LiveProblemChip(LiveProblemKind.MODEL_MISSING, "Bird model missing", FieldStatusTone.PROBLEM))
        is FieldClassifierAvailability.LoadFailed -> add(LiveProblemChip(LiveProblemKind.MODEL_FAILED, "Bird model failed to load", FieldStatusTone.PROBLEM))
        else -> Unit
    }
    if (session != null && !solo) addSessionProblems(session)
}

private fun MutableList<LiveProblemChip>.addSessionProblems(session: FieldSessionStatus) {
    val sync = session.sync
    val picture = session.picture
    val ownNodeId = picture?.ownNodeId ?: sync?.nodeId
    val mutedNodeIds = sync?.mutedNodeIds.orEmpty()
    // Joiners learn their own inaudible chirp from their round; the host also lists every muted emitter.
    if (sync?.lastLocalRound?.ownChirpInaudible == true || (ownNodeId != null && ownNodeId in mutedNodeIds)) {
        add(LiveProblemChip(LiveProblemKind.SPEAKER_MUTED, "Speaker muted or too quiet", FieldStatusTone.WARNING))
    }
    mutedNodeIds.filter { it != ownNodeId }.forEach { nodeId ->
        val name = picture?.phoneName(nodeId) ?: "Partner"
        add(LiveProblemChip(LiveProblemKind.PARTNER_SPEAKER_MUTED, "$name: speaker muted or too quiet", FieldStatusTone.WARNING))
    }
    // A partner in the picture, or envelopes once received, means we had one.
    val hadPartner = picture?.nodes?.any { !it.isSelf } == true || session.transport.envelopesReceived > 0
    if (hadPartner && session.transport.connectedPeerCount == 0) add(LiveProblemChip(LiveProblemKind.CONNECTION_LOST, "Connection lost", FieldStatusTone.PROBLEM))
    session.failure?.let { add(LiveProblemChip(LiveProblemKind.SESSION_STOPPED, "Stopped: $it", FieldStatusTone.PROBLEM)) }
}
