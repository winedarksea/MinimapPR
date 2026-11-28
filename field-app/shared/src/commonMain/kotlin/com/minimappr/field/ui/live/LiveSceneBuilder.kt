package com.minimappr.field.ui.live

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.classify.commonNameOrId
import com.minimappr.field.ffi.FieldPictureCoupleBearing
import com.minimappr.field.ffi.FieldPictureEntity
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.ffi.FieldSyncStatus
import kotlin.math.atan2
import kotlin.math.hypot

/** Everything the scene builder reads besides the picture. */
data class LiveSceneInputs(
    val sync: FieldSyncStatus?,
    val names: FieldSpeciesNameLookup,
    val liveViewConfiguration: FieldLiveViewConfiguration,
    val screenConfiguration: LiveScreenConfiguration,
    val entityPositionUncertainty: LiveEntityPositionUncertaintyReader,
    /** [speciesRows] of the same picture (newest first): what "heard nearby" rings are drawn for. */
    val speciesRows: List<SpeciesRow>,
)

/**
 * The picture as a metres-only scene. Adapts to how many phones are synced
 * into one frame (1: heard nearby, 2: mirrored directions, 3+: positions)
 * with no mode to choose: each sound is drawn as the best thing the
 * picture supports. A located entity becomes a position only under the
 * uncertainty limit; otherwise its bearing fan, otherwise the pair
 * directions of its calls, otherwise a "heard nearby" ring.
 */
fun FieldSessionPicture.liveSceneModel(inputs: LiveSceneInputs): LiveSceneModel {
    val frame = resolveLiveSceneFrame(inputs.sync)
    val islandEntities = entities
        .filter { frame.layoutIslandId != null && it.islandId == frame.layoutIslandId }
        .sortedByDescending { it.lastHeardReferenceS }
        .take(inputs.screenConfiguration.sceneMaximumEntityCount)
    val positions = gatedPositions(islandEntities, frame, inputs)
    val positionedKeys = positions.map { it.soundKey }.toSet()
    val directions = entityDirections(islandEntities.filter { it.soundKey() !in positionedKeys }, frame, inputs) +
        pairDirections(frame, positionedKeys, inputs)
    val heardNearby = heardNearbyRings(frame, positionedKeys + directions.map { it.soundKey }, inputs)
    val fit = fitLiveSceneView(frame.phones, positions, inputs.liveViewConfiguration, inputs.screenConfiguration)
    return LiveSceneModel(frame.kind, frame.phones, positions, directions, heardNearby, fit.center, fit.halfExtentMeters, fit.scaleBarMeters)
}

/** Before the first picture: this phone alone (its node id is not known yet). */
fun thisPhoneOnlyLiveScene(liveViewConfiguration: FieldLiveViewConfiguration, screenConfiguration: LiveScreenConfiguration): LiveSceneModel {
    val phones = listOf(LiveScenePhone(nodeId = 0u, displayName = "this phone", isSelf = true, LiveScenePoint(0.0, 0.0), horizontalUncertaintyMeters = null))
    val fit = fitLiveSceneView(phones, emptyList(), liveViewConfiguration, screenConfiguration)
    return LiveSceneModel(LiveSceneFrameKind.SINGLE_PHONE, phones, emptyList(), emptyList(), emptyList(), fit.center, fit.halfExtentMeters, fit.scaleBarMeters)
}

private fun FieldPictureEntity.soundKey(): LiveSoundKey = LiveSoundKey(species.firstOrNull()?.labelId)

private fun LiveSceneInputs.shortLabel(labelId: UInt?): String =
    names.commonNameOrId(labelId).truncatedWithEllipsis(liveViewConfiguration.plotNewestBearingLabelMaximumCharacters)

/** The gate: a known uncertainty at or under the limit. Unknown fails closed. */
private fun gatedPositions(islandEntities: List<FieldPictureEntity>, frame: LiveSceneFrame, inputs: LiveSceneInputs): List<LiveScenePosition> {
    val transform = frame.enuToScene ?: return emptyList()
    val limitM = inputs.screenConfiguration.positionMaximumHorizontalUncertaintyMeters
    return islandEntities.mapNotNull { entity ->
        val east = entity.eastM ?: return@mapNotNull null
        val north = entity.northM ?: return@mapNotNull null
        val uncertaintyM = inputs.entityPositionUncertainty.horizontalPositionUncertaintyMeters(entity) ?: return@mapNotNull null
        if (uncertaintyM > limitM) return@mapNotNull null
        LiveScenePosition(entity.soundKey(), inputs.shortLabel(entity.species.firstOrNull()?.labelId), transform.point(east, north), uncertaintyM, ageRank = 0)
    }.mapIndexed { rank, position -> position.copy(ageRank = rank) }
}

/** One-ray fans from the phone that measured them (solved layouts only). */
private fun entityDirections(entities: List<FieldPictureEntity>, frame: LiveSceneFrame, inputs: LiveSceneInputs): List<LiveSceneDirection> {
    val transform = frame.enuToScene ?: return emptyList()
    return entities.mapNotNull { entity ->
        val fromPhone = entity.bearingFromNodeId?.let(frame::phone) ?: return@mapNotNull null
        val azimuth = entity.bearingAzimuthRad ?: return@mapNotNull null
        LiveSceneDirection(
            soundKey = entity.soundKey(),
            label = null,
            apex = fromPhone.position,
            measuredByNodeIds = listOf(fromPhone.nodeId),
            rayAnglesRad = listOf(transform.sceneAngleOfAzimuth(azimuth)),
            sigmaRad = entity.bearingSigmaRad,
            isUnclear = isDirectionSigmaUnclear(entity.bearingSigmaRad, inputs.liveViewConfiguration),
            ageRank = 0,
            nearFieldCurves = emptyList(),
        )
    }.mapIndexed { rank, direction ->
        direction.copy(ageRank = rank, label = if (rank == 0) inputs.shortLabel(direction.soundKey.labelId) else null)
    }
}

/**
 * The newest few couple bearings between two placed phones, as two rays
 * mirrored about their line. The host emits at most one per call, so there
 * is no client-side merging. Sounds already drawn as positions are skipped.
 */
private fun FieldSessionPicture.pairDirections(frame: LiveSceneFrame, positionedKeys: Set<LiveSoundKey>, inputs: LiveSceneInputs): List<LiveSceneDirection> =
    coupleBearings
        .filter { frame.phone(it.nodeA) != null && frame.phone(it.nodeB) != null && LiveSoundKey(it.labelId) !in positionedKeys }
        .takeLast(inputs.liveViewConfiguration.plotMaximumCoupleBearingCount)
        .asReversed()
        .mapIndexedNotNull { rank, bearing -> mirroredPairDirection(bearing, frame, rank, inputs) }

private fun mirroredPairDirection(bearing: FieldPictureCoupleBearing, frame: LiveSceneFrame, rank: Int, inputs: LiveSceneInputs): LiveSceneDirection? {
    val phoneA = frame.phone(bearing.nodeA)?.position ?: return null
    val phoneB = frame.phone(bearing.nodeB)?.position ?: return null
    val lengthM = hypot(phoneB.xM - phoneA.xM, phoneB.yM - phoneA.yM)
    if (lengthM <= 0.0) return null
    // Couple frame: x along A → B, y = x turned +90°, origin at the midpoint.
    val axisX = (phoneB.xM - phoneA.xM) / lengthM
    val axisY = (phoneB.yM - phoneA.yM) / lengthM
    val apex = LiveScenePoint((phoneA.xM + phoneB.xM) / 2, (phoneA.yM + phoneB.yM) / 2)
    val axisAngle = atan2(axisY, axisX)
    val isUnclear = bearing.hasLargeSigma(inputs.liveViewConfiguration)
    fun coupleToScene(xM: Double, yM: Double) = LiveScenePoint(apex.xM + xM * axisX - yM * axisY, apex.yM + xM * axisY + yM * axisX)
    val curves = if (isUnclear || bearing.hyperbolaPoints.size < 2) {
        emptyList()
    } else {
        listOf(1.0, -1.0).map { ySign -> bearing.hyperbolaPoints.map { coupleToScene(it.xM, ySign * it.yM) } }
    }
    return LiveSceneDirection(
        soundKey = LiveSoundKey(bearing.labelId),
        label = if (rank == 0 && bearing.labelId != null) inputs.shortLabel(bearing.labelId) else null,
        apex = apex,
        measuredByNodeIds = listOf(bearing.nodeA, bearing.nodeB),
        rayAnglesRad = listOf(axisAngle + bearing.coneAngleRad, axisAngle - bearing.coneAngleRad),
        sigmaRad = bearing.coneSigmaRad,
        isUnclear = isUnclear,
        ageRank = rank,
        nearFieldCurves = curves,
    )
}

/** Newest sounds with nothing better to show: a ring around each placed phone that heard their newest call. */
private fun heardNearbyRings(frame: LiveSceneFrame, drawnKeys: Set<LiveSoundKey>, inputs: LiveSceneInputs): List<LiveSceneHeardNearby> =
    inputs.speciesRows
        .filter { LiveSoundKey(it.labelId) !in drawnKeys }
        .take(inputs.screenConfiguration.sceneMaximumHeardNearbyCount)
        .flatMapIndexed { rank, row ->
            row.newestCallHeardByNodeIds.filter { frame.phone(it) != null }.map { nodeId -> LiveSceneHeardNearby(LiveSoundKey(row.labelId), nodeId, rank) }
        }

private const val ELLIPSIS = "…"

internal fun String.truncatedWithEllipsis(maximumCharacters: Int): String =
    if (length <= maximumCharacters) this else take((maximumCharacters - ELLIPSIS.length).coerceAtLeast(1)).trimEnd() + ELLIPSIS
