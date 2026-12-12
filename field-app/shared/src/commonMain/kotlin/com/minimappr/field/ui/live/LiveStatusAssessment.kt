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
 * Clock health of every member in the picture, read from the v8 node clock
 * fields. [worstOffsetSigmaSeconds] covers the synced non-reference members
 * (the reference has no offset of its own).
 */
data class LiveClockHealth(val unsyncedNodeIds: List<UInt>, val worstOffsetSigmaSeconds: Double?) {
    val allSynced: Boolean get() = unsyncedNodeIds.isEmpty()
}

/** What this phone's island layout can support right now, from its age and shape. */
sealed interface LiveGeometryState {
    /** No layout holds this phone yet (or its age is unknown before clock lock). */
    data object NotRanged : LiveGeometryState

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

internal fun FieldSessionPicture.clockHealth(): LiveClockHealth = LiveClockHealth(
    unsyncedNodeIds = nodes.filter { !it.clockSynced }.map { it.nodeId },
    worstOffsetSigmaSeconds = nodes.filter { it.clockSynced && !it.isClockReference }.mapNotNull { it.clockOffsetSigmaS }.maxOrNull(),
)

internal fun FieldSessionPicture.geometryState(configuration: LiveStatusConfiguration): LiveGeometryState {
    val ownIslandId = nodes.firstOrNull { it.nodeId == ownNodeId }?.islandId ?: return LiveGeometryState.NotRanged
    val layoutAgeSeconds = islands.firstOrNull { it.islandId == ownIslandId }?.layoutAgeS ?: return LiveGeometryState.NotRanged
    if (layoutAgeSeconds > configuration.layoutStaleAfterSeconds) return LiveGeometryState.Stale(layoutAgeSeconds)
    val placed = nodes.filter { it.islandId == ownIslandId && it.eastM != null && it.northM != null }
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
 * The newest call's result from its own fields: located when an entity it
 * fed is pinpointed, a direction when it has a couple bearing or fed a
 * direction-known entity, otherwise heard only. The entity state is the
 * entity's current one (the picture has no per-call fix), so a call that
 * re-heard an already pinpointed bird reads as located.
 */
internal fun FieldSessionPicture.lastCall(): LiveLastCall? {
    val call = calls.lastOrNull() ?: return null
    val entityStates = call.entityIds().mapNotNull { id -> entities.firstOrNull { it.birdEntityId == id }?.state }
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
