package com.minimappr.field.ui.live

import com.minimappr.field.ffi.FieldPictureNode
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.ffi.FieldSyncStatus
import com.minimappr.field.ui.phoneName
import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

private const val QUARTER_TURN_RAD = PI / 2

/**
 * Island ENU (east, north) → scene: translate this phone to the origin,
 * then rotate by [rotationRad] (counter-clockwise).
 */
internal data class LiveSceneEnuTransform(val originEastM: Double, val originNorthM: Double, val rotationRad: Double) {
    fun point(eastM: Double, northM: Double): LiveScenePoint {
        val relativeEast = eastM - originEastM
        val relativeNorth = northM - originNorthM
        return LiveScenePoint(
            relativeEast * cos(rotationRad) - relativeNorth * sin(rotationRad),
            relativeEast * sin(rotationRad) + relativeNorth * cos(rotationRad),
        )
    }

    /** ENU azimuth (clockwise from the frame's north) → scene angle (counter-clockwise from +x). */
    fun sceneAngleOfAzimuth(azimuthRad: Double): Double = QUARTER_TURN_RAD - azimuthRad + rotationRad
}

/** The phones placed in one frame, and how island ENU maps into it (solved layouts only). */
internal data class LiveSceneFrame(
    val kind: LiveSceneFrameKind,
    val phones: List<LiveScenePhone>,
    val layoutIslandId: UInt?,
    val enuToScene: LiveSceneEnuTransform?,
) {
    fun phone(nodeId: UInt): LiveScenePhone? = phones.firstOrNull { it.nodeId == nodeId }
}

/** Placed only with finite east and north: a NaN layout coordinate is unplaced, not drawn (it would poison the view fit). */
private fun FieldPictureNode.eastNorth(): Pair<Double, Double>? {
    val east = eastM?.takeIf { it.isFinite() } ?: return null
    val north = northM?.takeIf { it.isFinite() } ?: return null
    return east to north
}

/**
 * Solved layout when this phone and at least one other share an island with
 * positions; else a synthesized pair from a chirp-ranged baseline (the
 * newest couple bearing with this phone, else the host's live peer range);
 * else this phone alone. A phone outside the frame is not synced yet: it
 * shows in the header only.
 */
internal fun FieldSessionPicture.resolveLiveSceneFrame(sync: FieldSyncStatus?): LiveSceneFrame =
    solvedLayoutFrame() ?: synthesizedPairFrame(sync) ?: singlePhoneFrame()

private fun FieldSessionPicture.solvedLayoutFrame(): LiveSceneFrame? {
    val self = nodes.firstOrNull { it.nodeId == ownNodeId } ?: return null
    val islandId = self.islandId ?: return null
    val (selfEast, selfNorth) = self.eastNorth() ?: return null
    val placedNodes = nodes.filter { it.islandId == islandId && it.eastNorth() != null }.sortedBy { it.nodeId }
    val axisPartner = placedNodes.firstOrNull { it.nodeId != ownNodeId } ?: return null
    val (partnerEast, partnerNorth) = axisPartner.eastNorth() ?: return null
    if (hypot(partnerEast - selfEast, partnerNorth - selfNorth) <= 0.0) return null
    val transform = LiveSceneEnuTransform(selfEast, selfNorth, -atan2(partnerNorth - selfNorth, partnerEast - selfEast))
    val phones = placedNodes.mapNotNull { node ->
        node.eastNorth()?.let { (east, north) ->
            LiveScenePhone(node.nodeId, phoneName(node.nodeId), node.nodeId == ownNodeId, transform.point(east, north), node.horizontalSigmaM?.takeIf { it.isFinite() })
        }
    }
    return LiveSceneFrame(LiveSceneFrameKind.SOLVED_LAYOUT, phones, islandId, transform)
}

private fun FieldSessionPicture.synthesizedPairFrame(sync: FieldSyncStatus?): LiveSceneFrame? {
    val (partnerId, baselineM) = rangedPartnerOfThisPhone(sync) ?: return null
    if (!baselineM.isFinite() || baselineM <= 0.0) return null
    val phones = listOf(
        LiveScenePhone(ownNodeId, phoneName(ownNodeId), isSelf = true, LiveScenePoint(0.0, 0.0), horizontalUncertaintyMeters = null),
        LiveScenePhone(partnerId, phoneName(partnerId), isSelf = false, LiveScenePoint(baselineM, 0.0), horizontalUncertaintyMeters = null),
    )
    return LiveSceneFrame(LiveSceneFrameKind.SYNTHESIZED_PAIR, phones, layoutIslandId = null, enuToScene = null)
}

/** Partner and chirp-ranged baseline: the newest couple bearing with this phone, else the host's live peer range. */
private fun FieldSessionPicture.rangedPartnerOfThisPhone(sync: FieldSyncStatus?): Pair<UInt, Double>? {
    coupleBearings.lastOrNull { it.nodeA == ownNodeId || it.nodeB == ownNodeId }?.let { bearing ->
        return (if (bearing.nodeA == ownNodeId) bearing.nodeB else bearing.nodeA) to bearing.baselineM
    }
    val rangedPeer = sync?.peers?.filter { it.nodeId != ownNodeId && it.rangeM != null }?.minByOrNull { it.nodeId } ?: return null
    return rangedPeer.nodeId to (rangedPeer.rangeM ?: return null)
}

private fun FieldSessionPicture.singlePhoneFrame(): LiveSceneFrame = LiveSceneFrame(
    LiveSceneFrameKind.SINGLE_PHONE,
    listOf(LiveScenePhone(ownNodeId, phoneName(ownNodeId), isSelf = true, LiveScenePoint(0.0, 0.0), horizontalUncertaintyMeters = null)),
    layoutIslandId = null,
    enuToScene = null,
)
