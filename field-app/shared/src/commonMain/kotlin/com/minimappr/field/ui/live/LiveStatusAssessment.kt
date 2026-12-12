package com.minimappr.field.ui.live

import com.minimappr.field.ffi.FieldEntityState
import com.minimappr.field.ffi.FieldPictureCall
import com.minimappr.field.ffi.FieldPictureNode
import com.minimappr.field.ffi.FieldSessionPicture
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.sin

private const val NANOSECONDS_PER_SECOND = 1e9

/**
 * Clock health of the phones a fix would use (see [clockHealth]), from the
 * v8 node clock fields. [worstOffsetSigmaSeconds] is the largest offset σ
 * from the island's reference phone among the synced others; the reference
 * itself has no offset, and an error common to all clocks cancels in
 * arrival-time differences.
 */
data class LiveClockHealth(val unsyncedNodeIds: List<UInt>, val worstOffsetSigmaSeconds: Double?) {
    val allSynced: Boolean get() = unsyncedNodeIds.isEmpty()
}

/** What this phone's island layout can support right now, from its age and shape. */
sealed interface LiveGeometryState {
    /** No layout holds this phone yet (or its age is unknown before clock lock). */
    data object NotRanged : LiveGeometryState

    /** Other phones are placed in a layout, this phone is not (it joined or moved island since). */
    data object SelfNotPlaced : LiveGeometryState

    /** Ranged too long ago: phones may have moved since. */
    data class Stale(val layoutAgeSeconds: Double) : LiveGeometryState

    /** Only two phones placed: directions, never a fix. */
    data class PairOnly(val layoutAgeSeconds: Double) : LiveGeometryState

    /** Three or more phones near one line; [phoneToMoveNodeId] is the middle one along it. */
    data class Collinear(val layoutAgeSeconds: Double, val phoneToMoveNodeId: UInt, val maximumOffLineMeters: Double) : LiveGeometryState

    data class Usable(val layoutAgeSeconds: Double, val placedPhoneCount: Int) : LiveGeometryState
}

enum class LiveLastCallResult { LOCATED, DIRECTION_ONLY, HEARD_ONLY }

/** The newest call's own outcome; [ageSeconds] null before clock lock or for an anchorless call. */
data class LiveLastCall(val result: LiveLastCallResult, val localizable: Boolean, val ageSeconds: Double?)

/**
 * Only the phones a fix would use: those placed in this phone's island
 * layout (this phone alone while it is unplaced). Members are never dropped
 * from `picture.nodes`, so counting every member would let a departed phone
 * or an unplaced newcomer hold "not synced" forever.
 */
internal fun FieldSessionPicture.clockHealth(): LiveClockHealth {
    val ownNode = nodes.firstOrNull { it.nodeId == ownNodeId }
    val relevant = ownNode?.islandId?.let { placedOnIsland(it) }?.takeIf { it.isNotEmpty() } ?: listOfNotNull(ownNode)
    return LiveClockHealth(
        unsyncedNodeIds = relevant.filter { !it.clockSynced }.map { it.nodeId },
        worstOffsetSigmaSeconds = relevant.filter { it.clockSynced && !it.isClockReference }.mapNotNull { it.clockOffsetSigmaS }.maxOrNull(),
    )
}

/** Nodes of [islandId] with a finite layout position (a NaN would make every line test false). */
private fun FieldSessionPicture.placedOnIsland(islandId: UInt): List<FieldPictureNode> =
    nodes.filter { it.islandId == islandId && it.eastM?.isFinite() == true && it.northM?.isFinite() == true }

internal fun FieldSessionPicture.geometryState(configuration: LiveStatusConfiguration): LiveGeometryState {
    val ownIslandId = nodes.firstOrNull { it.nodeId == ownNodeId }?.islandId
    if (ownIslandId == null) {
        val othersPlaced = nodes.any { node -> node.nodeId != ownNodeId && node.islandId?.let { placedOnIsland(it).isNotEmpty() } == true }
        return if (othersPlaced) LiveGeometryState.SelfNotPlaced else LiveGeometryState.NotRanged
    }
    val layoutAgeSeconds = islands.firstOrNull { it.islandId == ownIslandId }?.layoutAgeS ?: return LiveGeometryState.NotRanged
    if (layoutAgeSeconds > configuration.layoutStaleAfterSeconds) return LiveGeometryState.Stale(layoutAgeSeconds)
    val placed = placedOnIsland(ownIslandId)
    if (placed.size < 2) return LiveGeometryState.NotRanged
    if (placed.size == 2) return LiveGeometryState.PairOnly(layoutAgeSeconds)
    val line = bestFitLine(placed)
    val offLineLimitMeters = maxOf(configuration.collinearMinimumOffLineMeters, configuration.collinearMinimumOffLineFractionOfLength * line.lengthAlongMeters)
    if (line.maximumOffLineMeters < offLineLimitMeters) {
        return LiveGeometryState.Collinear(layoutAgeSeconds, line.middleNodeId, line.maximumOffLineMeters)
    }
    return LiveGeometryState.Usable(layoutAgeSeconds, placed.size)
}

/**
 * The newest call (latest onset; `calls` is in first-heard order, and only
 * without any onset time does that order decide) and its result from its own
 * fields: located when an entity it fed is pinpointed, a direction when it
 * has a couple bearing or fed a direction-known entity, otherwise heard
 * only. The entity state is the entity's current one (the picture has no
 * per-call fix), so it counts only for a localizable call: a call too weak
 * to localize that re-heard a pinpointed bird is heard only. A localizable
 * call re-hearing a pinpointed bird still reads as located.
 */
internal fun FieldSessionPicture.lastCall(): LiveLastCall? {
    val call = calls.filter { it.onsetSessionTimeNs != null }.maxByOrNull { it.onsetSessionTimeNs ?: Long.MIN_VALUE }
        ?: calls.lastOrNull()
        ?: return null
    val entityStates = if (call.localizable) call.entityIds().mapNotNull { id -> entities.firstOrNull { it.birdEntityId == id }?.state } else emptyList()
    val result = when {
        FieldEntityState.PINPOINTED in entityStates -> LiveLastCallResult.LOCATED
        call.coupleBearingCallId != null || FieldEntityState.DIRECTION_KNOWN in entityStates -> LiveLastCallResult.DIRECTION_ONLY
        else -> LiveLastCallResult.HEARD_ONLY
    }
    val ageSeconds = sessionTimeNs?.let { nowNs -> call.onsetSessionTimeNs?.let { (nowNs - it) / NANOSECONDS_PER_SECOND } }
    return LiveLastCall(result, call.localizable, ageSeconds)
}

private fun FieldPictureCall.entityIds(): List<ULong> = (birdEntityIds + listOfNotNull(birdEntityId)).distinct()

private data class LiveBestFitLine(val maximumOffLineMeters: Double, val lengthAlongMeters: Double, val middleNodeId: UInt)

/**
 * Total-least-squares line through the placed phones (principal axis of
 * their east/north spread). The middle phone along it is the one to move:
 * the outer two keep the longest baseline, and moving the middle one off it
 * gives the largest triangle for the same walk.
 */
private fun bestFitLine(placed: List<FieldPictureNode>): LiveBestFitLine {
    val points = placed.mapNotNull { node -> node.eastM?.let { east -> node.northM?.let { north -> Triple(node.nodeId, east, north) } } }
    val meanEast = points.sumOf { it.second } / points.size
    val meanNorth = points.sumOf { it.third } / points.size
    var eastEast = 0.0
    var northNorth = 0.0
    var eastNorth = 0.0
    points.forEach { (_, east, north) ->
        val dEast = east - meanEast
        val dNorth = north - meanNorth
        eastEast += dEast * dEast
        northNorth += dNorth * dNorth
        eastNorth += dEast * dNorth
    }
    val axisAngleRad = 0.5 * atan2(2.0 * eastNorth, eastEast - northNorth)
    val alongEast = cos(axisAngleRad)
    val alongNorth = sin(axisAngleRad)
    val maximumOffLine = points.maxOf { (_, east, north) -> abs(-(east - meanEast) * alongNorth + (north - meanNorth) * alongEast) }
    val byPositionAlong = points
        .map { (nodeId, east, north) -> nodeId to (east - meanEast) * alongEast + (north - meanNorth) * alongNorth }
        .sortedBy { it.second }
    val lengthAlong = byPositionAlong.last().second - byPositionAlong.first().second
    return LiveBestFitLine(maximumOffLine, lengthAlong, byPositionAlong[byPositionAlong.size / 2].first)
}
