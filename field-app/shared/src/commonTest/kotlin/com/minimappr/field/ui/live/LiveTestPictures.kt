package com.minimappr.field.ui.live

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.classify.BirdnetV3Label
import com.minimappr.field.classify.FieldRegionalPicture
import com.minimappr.field.ffi.FieldSessionRegion
import com.minimappr.field.classify.birdnetRowOfSessionLabelId
import com.minimappr.field.classify.FieldRegionalCheckState
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.ffi.FieldChirpScheduleMode
import com.minimappr.field.ffi.FieldChirpWaveformKind
import com.minimappr.field.ffi.FieldChirpWaveformSpec
import com.minimappr.field.ffi.FieldCouplePoint
import com.minimappr.field.ffi.FieldDeviceRole
import com.minimappr.field.ffi.FieldEntityState
import com.minimappr.field.ffi.FieldLocalRoundStatus
import com.minimappr.field.ffi.FieldPeerSyncStatus
import com.minimappr.field.ffi.FieldPictureCall
import com.minimappr.field.ffi.FieldPictureCoupleBearing
import com.minimappr.field.ffi.FieldPictureDetection
import com.minimappr.field.ffi.FieldPictureEntity
import com.minimappr.field.ffi.FieldPictureIsland
import com.minimappr.field.ffi.FieldPictureNode
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.ffi.FieldSessionSettings
import com.minimappr.field.ffi.FieldSpeciesScore
import com.minimappr.field.ffi.FieldSyncStatus
import com.minimappr.field.session.callCaptureTimesNs
import com.minimappr.field.ui.NotificationSpeciesSummary
import com.minimappr.field.ui.notificationSpeciesOf

/** The lock-screen words for a picture on its own, as in a session that has just polled it for the first time. */
internal fun FieldSessionPicture.notificationSpecies(
    names: FieldSpeciesNameLookup,
    configuration: FieldLiveViewConfiguration,
    regional: FieldRegionalPicture = FieldRegionalPicture.INACTIVE,
): NotificationSpeciesSummary? = headlineCall(names, configuration, regional)?.let(::notificationSpeciesOf)

/** Shared picture fixtures for the Live screen model tests (ids, names, builders). */
internal object LiveTestPictures {
    /** Robin likely, wren unlikely; everything else has no entry. */
    val regionWhereWrensAreRare by lazy {
        FieldRegionalPicture(
            FieldRegionalCheckState.ACTIVE, 48, 0.03f, 0.7f, FieldSessionRegion(45.0, -93.3, 48u),
            FloatArray(wrenId.toInt() + 1) { Float.NaN }.also {
                it[robinId.toInt()] = 0.99f
                it[wrenId.toInt()] = 0.001f
            },
            ::birdnetRowOfSessionLabelId,
        )
    }
    const val SECOND_NS = 1_000_000_000L
    val selfId = 10u
    val partnerId = 20u
    val thirdId = 30u
    val robinId = 11_173u
    val wrenId = 11_500u
    val humanId = 5_130u
    val dogId = 2_000u
    val names = FieldSpeciesNameLookup { labelId ->
        when (labelId) {
            robinId.toInt() -> BirdnetV3Label("x", "Turdus migratorius", "American Robin", "Aves")
            wrenId.toInt() -> BirdnetV3Label("w", "Troglodytes aedon", "House Wren", "Aves")
            humanId.toInt() -> BirdnetV3Label("h", "Homo sapiens", "Human", "Mammalia")
            dogId.toInt() -> BirdnetV3Label("d", "Canis familiaris", "Dog", "Mammalia")
            else -> null
        }
    }
    val liveViewConfiguration = FieldLiveViewConfiguration()

    fun sessionSettings(soundCategories: List<FieldReportableSoundCategory>) = FieldSessionSettings(
        settingsEpoch = 1u, scheduleMode = FieldChirpScheduleMode.PERIODIC, periodicRoundIntervalMs = 10_000u, scheduleLeadTimeMs = 500u,
        slotDurationMs = 300u, coarseScheduleUncertaintyMs = 50u,
        waveform = FieldChirpWaveformSpec(FieldChirpWaveformKind.UP_DOWN_HYPERBOLIC, 12_000.0, 18_000.0, 0.05), airTemperatureC = 20.0,
        reportableSoundCategories = soundCategories, stage1Modes = emptyList(), classifierMembers = emptyList(), locallyMissingClassifierModelIds = emptyList(),
    )
    val screenConfiguration = LiveScreenConfiguration()

    /** A member; [east] null = not in a solved layout. [clockSynced] defaults to "placed means synced". */
    @Suppress("LongParameterList")
    fun node(
        id: UInt,
        isSelf: Boolean,
        east: Double?,
        north: Double? = east?.let { 0.0 },
        displayName: String? = null,
        sigmaM: Double? = null,
        clockSynced: Boolean = east != null,
        clockOffsetSigmaS: Double? = if (clockSynced) 20e-6 else null,
    ) = FieldPictureNode(
        id, isSelf, if (isSelf) "Pixel 7a" else if (id == thirdId) "pixel_3a" else "SM-A037F", true,
        if (east != null) 1u else null, east, north, null, sigmaM, displayName,
        clockSynced = clockSynced, isClockReference = clockSynced && isSelf, clockOffsetSigmaS = clockOffsetSigmaS,
    )

    /** Island 1 (the fixtures' only island): a fresh layout and clock model, mirror resolved unless told otherwise. */
    fun island(
        layoutAgeS: Double? = 5.0,
        mirrorResolved: Boolean = true,
        chiralityLocked: Boolean = false,
        chiralityConfidence: Double? = if (mirrorResolved) 0.97 else 0.6,
        clockModelAgeS: Double? = 5.0,
    ) = FieldPictureIsland(
        islandId = 1u, layoutEpoch = layoutAgeS?.let { 2u }, layoutAgeS = layoutAgeS, chiralityLocked = chiralityLocked,
        chiralityConfidence = chiralityConfidence, mirrorResolved = mirrorResolved, clockEpoch = clockModelAgeS?.let { 1u },
        clockReferenceNodeId = clockModelAgeS?.let { selfId }, clockModelAgeS = clockModelAgeS,
    )

    @Suppress("LongParameterList")
    fun bearing(
        thetaRad: Double,
        nearer: UInt?,
        centreNs: Long?,
        sigmaRad: Double = 0.05,
        label: UInt = robinId,
        callId: ULong = 1u,
        nodeA: UInt = selfId,
        nodeB: UInt = partnerId,
        birdEntityId: ULong? = 7u,
    ) = FieldPictureCoupleBearing(
        callId = callId, islandId = 1u, nodeA = nodeA, nodeB = nodeB, tdoaS = 0.003, tdoaSigmaS = 0.0001, baselineM = 1.5,
        baselineSigmaM = 0.02, coneAngleRad = thetaRad, coneSigmaRad = sigmaRad, nearerNode = nearer, labelId = label, score = 0.8f,
        birdEntityId = birdEntityId, contributingOnsetFrames = 4u, centreReferenceS = 1.0, centreSessionTimeNs = centreNs,
        callOnsetSessionTimeNs = centreNs, firstDetectedOnsetOffsetS = 0.26,
        hyperbolaPoints = listOf(FieldCouplePoint(1.0, 1.0), FieldCouplePoint(3.0, 4.0)), eventLogSequence = 3u,
    )

    @Suppress("LongParameterList")
    fun detection(node: UInt, sessionNs: Long?, score: Float, label: UInt = robinId, callId: ULong? = 1u, birdEntityId: ULong? = null) = FieldPictureDetection(
        nodeId = node, localSequence = 1u, labelId = label, score = score, species = listOf(FieldSpeciesScore(label, score)),
        windowFirstDeviceSampleIndex = 48_000u, windowSampleCount = 144_000u, sessionTimeNs = sessionNs, referenceTimeS = 1.0,
        stage1ContrastDb = 12f, eventLogSequence = 2u, callId = callId, anchorOnsetSessionTimeNs = sessionNs?.plus(SECOND_NS / 2),
        birdEntityId = birdEntityId,
    )

    @Suppress("LongParameterList")
    fun call(
        callId: ULong,
        onsetNs: Long?,
        score: Float,
        heardBy: List<UInt>,
        label: UInt? = robinId,
        bearingCallId: ULong? = null,
        windowCount: UInt = 1u,
        birdEntityIds: List<ULong> = emptyList(),
    ) = FieldPictureCall(
        callId = callId, labelId = label, bestScore = score, heardByNodeIds = heardBy, detectionCount = windowCount,
        onsetReferenceS = null, onsetSessionTimeNs = onsetNs, localizable = true, coupleBearingCallId = bearingCallId,
        birdEntityId = birdEntityIds.singleOrNull(), birdEntityIds = birdEntityIds,
    )

    @Suppress("LongParameterList")
    fun entity(
        id: ULong,
        east: Double?,
        north: Double?,
        label: UInt? = robinId,
        lastHeardS: Double = 1.0,
        bearingFrom: UInt? = null,
        azimuthRad: Double? = null,
        bearingSigmaRad: Double? = null,
        relativeSigmaM: Double? = null,
        contourRadiusM: Double? = null,
        lastHeardSessionNs: Long? = null,
        /** The call that placed it; null as from a phone that does not know. */
        positionCallId: ULong? = null,
        positionSessionNs: Long? = lastHeardSessionNs.takeIf { positionCallId != null },
    ) = FieldPictureEntity(
        birdEntityId = id, state = if (east != null) FieldEntityState.PINPOINTED else FieldEntityState.DIRECTION_KNOWN, islandId = 1u,
        eastM = east, northM = north, upM = null, bearingFromNodeId = bearingFrom, bearingAzimuthRad = azimuthRad, bearingSigmaRad = bearingSigmaRad,
        species = listOfNotNull(label?.let { FieldSpeciesScore(it, 0.7f) }), lastHeardReferenceS = lastHeardS, lastHeardSessionTimeNs = lastHeardSessionNs, eventLogSequence = 4u,
        horizontalPositionUncertaintyM = contourRadiusM, relativeHorizontalSigmaM = relativeSigmaM,
        positionCallId = positionCallId, positionSessionTimeNs = positionSessionNs,
    )

    /** Self + partner on the layout's east axis 1.5 m apart (the original two-phone fixture). */
    @Suppress("LongParameterList")
    fun picture(
        bearings: List<FieldPictureCoupleBearing>,
        detections: List<FieldPictureDetection>,
        calls: List<FieldPictureCall> = emptyList(),
        partnerDisplayName: String? = null,
        nodes: List<FieldPictureNode> = listOf(node(selfId, true, 0.0), node(partnerId, false, 1.5, displayName = partnerDisplayName)),
        entities: List<FieldPictureEntity> = emptyList(),
        islands: List<FieldPictureIsland> = listOf(island()),
    ) = FieldSessionPicture(
        sessionTimeNs = 100 * SECOND_NS, ownNodeId = selfId, hostNodeId = selfId, eventLogHeadSequence = 5u,
        nodes = nodes, entities = entities, coupleBearings = bearings, recentDetections = detections, calls = calls, islands = islands,
    )

    fun peer(id: UInt, rangeM: Double?) = FieldPeerSyncStatus(
        nodeId = id, rangeM = rangeM, roundClockOffsetUs = null, roundClockOffsetSigmaUs = null, filteredClockOffsetUs = null,
        filteredClockOffsetSigmaUs = null, rateOffsetPpm = null, lastInnovationSigma = null, lastFilterOutcome = "accepted", lastRoundId = 1u,
        isReference = false, referenceNodeId = selfId, roundReferenceTimeS = 0.0,
    )

    fun syncStatus(
        peers: List<FieldPeerSyncStatus> = emptyList(),
        mutedNodeIds: List<UInt> = emptyList(),
        ownChirpInaudible: Boolean = false,
        transportUnsealed: Boolean = true,
    ) = FieldSyncStatus(
        role = FieldDeviceRole.HOST, nodeId = selfId, hostNodeId = selfId, sessionIdHex = "ab", joined = true, sessionClockAligned = true,
        sessionClockOffsetMs = null, sessionClockBestRoundTripMs = null, clockProbeExchangesAccepted = 0u, ownClockInSync = true,
        ownClockOffsetUs = null, ownClockRatePpm = null, captureAnchorCount = 0u, captureRateOffsetPpm = null, captureAnchorResidualUs = null,
        captureGapCount = 0u, roundsStarted = 0u, roundsCompleted = 0u, roundsHeard = 0u, emissionsRequested = 0u, emissionsPlayed = 0u,
        emissionsSkipped = 0u, mutedNodeIds = mutedNodeIds,
        lastLocalRound = FieldLocalRoundStatus(roundId = 1u, ownEmissionPlayed = true, ownChirpInaudible = ownChirpInaudible, unsearchableSlotCount = 0u, slots = emptyList()),
        peers = peers, rangedPairs = emptyList(), transportUnsealed = transportUnsealed, memberGnssFixes = emptyList(),
    )

    fun sceneOf(
        picture: FieldSessionPicture,
        sync: FieldSyncStatus? = null,
        uncertainty: LiveEntityPositionUncertaintyReader = LiveEntityPositionUncertaintyReader.FROM_PICTURE,
    ): LiveSceneModel = picture.liveSceneModel(
        LiveSceneInputs(sync, names, liveViewConfiguration, screenConfiguration, uncertainty, picture.callCaptureTimesNs()),
    )

    fun cardsOf(picture: FieldSessionPicture, scene: LiveSceneModel): List<LiveSpeciesCard> =
        picture.liveSpeciesCards(picture.speciesRows(names, liveViewConfiguration), scene, liveViewConfiguration)
}
