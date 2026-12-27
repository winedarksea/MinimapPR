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
    /** `FieldSessionStatus.callCaptureTimesNs`: what ages a "heard nearby" ring. */
    val callCaptureTimesNs: Map<ULong, Long>,
)

/**
 * The picture as a metres-only scene. Adapts to how many phones are synced
 * into one frame (1: heard nearby, 2: mirrored directions, 3+: positions)
 * with no mode to choose. Every shape is one tracked bird or one call
 * (never a species): a bird is a position when its relative 1σ passes the
 * gate, else its bearing fan; a call whose bird is not drawn is its pair
 * bearing, else a "heard nearby" ring.
 */
fun FieldSessionPicture.liveSceneModel(inputs: LiveSceneInputs): LiveSceneModel {
    val frame = resolveLiveSceneFrame(inputs.sync)
    val islandEntities = entities
        .filter { frame.layoutIslandId != null && it.islandId == frame.layoutIslandId }
        .sortedByDescending { it.lastHeardReferenceS }
        .take(inputs.screenConfiguration.sceneMaximumEntityCount)
    val newestCallIdsByBird = newestCallIdsByBird(inputs)
    val positions = gatedPositions(islandEntities, frame, newestCallIdsByBird, inputs)
    val positionedEntityIds = positions.map { it.shapeId.birdEntityId }.toSet()
    val fans = entityDirections(islandEntities.filter { it.birdEntityId !in positionedEntityIds }, frame, newestCallIdsByBird, inputs)
    val entityIdsWithOwnShape = positionedEntityIds + fans.mapNotNull { (it.shapeId as? LiveShapeId.BirdEntity)?.birdEntityId }
    val pairs = pairDirections(frame, entityIdsWithOwnShape, inputs)
    val heardNearby = heardNearbyRings(frame, entityIdsWithOwnShape + pairs.flatMap { it.second }, pairs.map { it.first.shapeId }.toSet(), inputs)
    val fit = fitLiveSceneView(frame.phones, positions, inputs.liveViewConfiguration, inputs.screenConfiguration)
    return LiveSceneModel(
        frame.kind, frame.phones, positions, fans + pairs.map { it.first }, heardNearby, fit.center, fit.halfExtentMeters, fit.scaleBarMeters,
        layoutMayBeMirrored = frame.kind == LiveSceneFrameKind.SOLVED_LAYOUT && layoutMayBeMirrored(frame.layoutIslandId),
    )
}

/** Before the first picture: this phone alone (its node id is not known yet). */
fun thisPhoneOnlyLiveScene(liveViewConfiguration: FieldLiveViewConfiguration, screenConfiguration: LiveScreenConfiguration): LiveSceneModel {
    val phones = listOf(LiveScenePhone(nodeId = 0u, displayName = "this phone", isSelf = true, LiveScenePoint(0.0, 0.0), horizontalUncertaintyMeters = null))
    val fit = fitLiveSceneView(phones, emptyList(), liveViewConfiguration, screenConfiguration)
    return LiveSceneModel(
        LiveSceneFrameKind.SINGLE_PHONE, phones, emptyList(), emptyList(), emptyList(), fit.center, fit.halfExtentMeters, fit.scaleBarMeters,
        layoutMayBeMirrored = false,
    )
}

private fun FieldPictureEntity.soundKey(): LiveSoundKey = LiveSoundKey.of(species.firstOrNull()?.labelId, LiveShapeId.BirdEntity(birdEntityId))

/** By bird: its newest call by capture time. */
private fun FieldSessionPicture.newestCallIdsByBird(inputs: LiveSceneInputs): Map<ULong, ULong> = buildMap {
    callsNewestFirst(LiveCallOrder.CAPTURE_TIME, inputs.callCaptureTimesNs).forEach { (call) -> call.birdEntityIds.forEach { bird -> if (bird !in this) put(bird, call.callId) } }
}

private fun FieldSessionPicture.placementOf(entity: FieldPictureEntity, newestCallIdsByBird: Map<ULong, ULong>) =
    LivePlacement(entity.positionCallId, ageSecondsOf(entity.positionSessionTimeNs), newestCallIdsByBird[entity.birdEntityId])

private fun LiveSceneInputs.shortLabel(labelId: UInt?): String =
    names.commonNameOrId(labelId).truncatedWithEllipsis(liveViewConfiguration.plotNewestBearingLabelMaximumCharacters)

/** The gate: a known relative 1σ at or under the 1σ limit. Unknown fails closed. */
private fun FieldSessionPicture.gatedPositions(
    islandEntities: List<FieldPictureEntity>,
    frame: LiveSceneFrame,
    newestCallIdsByBird: Map<ULong, ULong>,
    inputs: LiveSceneInputs,
): List<LiveScenePosition> {
    val transform = frame.enuToScene ?: return emptyList()
    val limitM = inputs.screenConfiguration.positionMaximumRelativeHorizontalOneSigmaRadiusMeters
    return islandEntities.mapNotNull { entity ->
        // Non-finite values are unknown: a NaN σ would pass `sigmaM > limitM` and pin.
        val east = entity.eastM?.takeIf { it.isFinite() } ?: return@mapNotNull null
        val north = entity.northM?.takeIf { it.isFinite() } ?: return@mapNotNull null
        val sigmaM = inputs.entityPositionUncertainty.relativeHorizontalSigmaMeters(entity)?.takeIf { it.isFinite() } ?: return@mapNotNull null
        if (sigmaM > limitM) return@mapNotNull null
        LiveScenePosition(
            shapeId = LiveShapeId.BirdEntity(entity.birdEntityId),
            soundKey = entity.soundKey(),
            label = inputs.shortLabel(entity.species.firstOrNull()?.labelId),
            position = transform.point(east, north),
            relativeHorizontalSigmaMeters = sigmaM,
            lastHeardAgeSeconds = ageSecondsOf(entity.lastHeardSessionTimeNs),
            placement = placementOf(entity, newestCallIdsByBird),
            ageRank = 0,
        )
    }.mapIndexed { rank, position -> position.copy(ageRank = rank) }
}

/** One-ray fans from the phone that measured them (solved layouts only). */
private fun FieldSessionPicture.entityDirections(
    entities: List<FieldPictureEntity>,
    frame: LiveSceneFrame,
    newestCallIdsByBird: Map<ULong, ULong>,
    inputs: LiveSceneInputs,
): List<LiveSceneDirection> {
    val transform = frame.enuToScene ?: return emptyList()
    return entities.mapNotNull { entity ->
        val fromPhone = entity.bearingFromNodeId?.let(frame::phone) ?: return@mapNotNull null
        val azimuth = entity.bearingAzimuthRad?.takeIf { it.isFinite() } ?: return@mapNotNull null
        LiveSceneDirection(
            shapeId = LiveShapeId.BirdEntity(entity.birdEntityId),
            soundKey = entity.soundKey(),
            label = null,
            apex = fromPhone.position,
            measuredByNodeIds = listOf(fromPhone.nodeId),
            rayAnglesRad = listOf(transform.sceneAngleOfAzimuth(azimuth)),
            // Non-finite σ is unknown: "unclear", never formatted as a number.
            sigmaRad = entity.bearingSigmaRad?.takeIf { it.isFinite() },
            isUnclear = isDirectionSigmaUnclear(entity.bearingSigmaRad, inputs.liveViewConfiguration),
            lastHeardAgeSeconds = ageSecondsOf(entity.lastHeardSessionTimeNs),
            placement = placementOf(entity, newestCallIdsByBird),
            ageRank = 0,
            nearFieldCurves = emptyList(),
        )
    }.mapIndexed { rank, direction ->
        direction.copy(ageRank = rank, label = if (rank == 0) inputs.shortLabel(direction.soundKey.labelId) else null)
    }
}

/**
 * The newest few couple bearings between two placed phones, as two rays
 * mirrored about their line, each paired with the birds its call currently
 * fed. The host emits at most one per call, so there is no client-side
 * merging. A bearing is skipped when any of those birds already has its own
 * position or fan.
 */
private fun FieldSessionPicture.pairDirections(
    frame: LiveSceneFrame,
    entityIdsWithOwnShape: Set<ULong>,
    inputs: LiveSceneInputs,
): List<Pair<LiveSceneDirection, List<ULong>>> {
    val currentBirdsByBearingCallId = calls.mapNotNull { call -> call.coupleBearingCallId?.let { it to call.birdEntityIds } }.toMap()
    // The bearing's own bird id is logged once; a perched-hop revert later re-attributes the call's birds
    // without re-logging the bearing, so the call's current list wins when the picture still holds the call.
    fun currentBirds(bearing: FieldPictureCoupleBearing): List<ULong> = currentBirdsByBearingCallId[bearing.callId] ?: listOfNotNull(bearing.birdEntityId)
    return coupleBearings
        .filter { frame.phone(it.nodeA) != null && frame.phone(it.nodeB) != null && currentBirds(it).none(entityIdsWithOwnShape::contains) }
        .takeLast(inputs.liveViewConfiguration.plotMaximumCoupleBearingCount)
        .asReversed()
        .mapIndexedNotNull { rank, bearing -> mirroredPairDirection(bearing, frame, rank, inputs)?.let { it to currentBirds(bearing) } }
}

private fun FieldSessionPicture.mirroredPairDirection(bearing: FieldPictureCoupleBearing, frame: LiveSceneFrame, rank: Int, inputs: LiveSceneInputs): LiveSceneDirection? {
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
    val ageSeconds = ageSecondsOf(bearing.callOnsetSessionTimeNs ?: bearing.centreSessionTimeNs)
    return LiveSceneDirection(
        shapeId = LiveShapeId.Call(bearing.callId),
        soundKey = LiveSoundKey.of(bearing.labelId, LiveShapeId.Call(bearing.callId)),
        label = if (rank == 0 && bearing.labelId != null) inputs.shortLabel(bearing.labelId) else null,
        apex = apex,
        measuredByNodeIds = listOf(bearing.nodeA, bearing.nodeB),
        rayAnglesRad = listOf(axisAngle + bearing.coneAngleRad, axisAngle - bearing.coneAngleRad),
        sigmaRad = bearing.coneSigmaRad.takeIf { it.isFinite() },
        isUnclear = isUnclear,
        lastHeardAgeSeconds = ageSeconds,
        placement = LivePlacement(bearing.callId, ageSeconds, birdsNewestCallId = null),
        ageRank = rank,
        nearFieldCurves = curves,
    )
}

/**
 * Newest calls with nothing better drawn for them or their birds: a ring
 * around each placed phone that heard them. A bird is ringed at most once
 * (its newest call; a call that fed several birds claims them all); every
 * call with no bird gets its own. Calls no placed phone heard cannot be
 * drawn, so they do not use up the cap.
 */
private fun FieldSessionPicture.heardNearbyRings(
    frame: LiveSceneFrame,
    drawnEntityIds: Set<ULong>,
    drawnShapeIds: Set<LiveShapeId>,
    inputs: LiveSceneInputs,
): List<LiveSceneHeardNearby> {
    val ringedEntityIds = mutableSetOf<ULong>()
    return calls.asReversed()
        .filter { call -> call.birdEntityIds.none { it in drawnEntityIds } && call.coupleBearingCallId?.let { LiveShapeId.Call(it) in drawnShapeIds } != true }
        .map { call -> call to call.heardByNodeIds.distinct().sorted().filter { frame.phone(it) != null } }
        .filter { (_, placedNodeIds) -> placedNodeIds.isNotEmpty() }
        .filter { (call, _) -> call.birdEntityIds.none { it in ringedEntityIds }.also { if (it) ringedEntityIds += call.birdEntityIds } }
        .take(inputs.screenConfiguration.sceneMaximumHeardNearbyCount)
        .flatMapIndexed { rank, (call, placedNodeIds) ->
            placedNodeIds.map { nodeId ->
                LiveSceneHeardNearby(LiveShapeId.Call(call.callId), LiveSoundKey.of(call.labelId, LiveShapeId.Call(call.callId)), nodeId, ageSecondsOf(inputs.callCaptureTimesNs[call.callId]), rank)
            }
        }
}

private const val ELLIPSIS = "…"

internal fun String.truncatedWithEllipsis(maximumCharacters: Int): String =
    if (length <= maximumCharacters) this else take((maximumCharacters - ELLIPSIS.length).coerceAtLeast(1)).trimEnd() + ELLIPSIS
