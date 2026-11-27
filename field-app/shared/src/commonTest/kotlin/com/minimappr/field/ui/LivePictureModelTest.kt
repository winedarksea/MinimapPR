package com.minimappr.field.ui

import com.minimappr.field.classify.FieldClassifierAvailability

import com.minimappr.field.classify.FieldClassifierStatus

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.classify.BirdnetV3Label
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.ffi.FieldCouplePoint
import com.minimappr.field.ffi.FieldPictureCall
import com.minimappr.field.ffi.FieldPictureCoupleBearing
import com.minimappr.field.ffi.FieldPictureDetection
import com.minimappr.field.ffi.FieldPictureNode
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.ffi.FieldSpeciesScore
import com.minimappr.field.session.FieldSessionStatus
import com.minimappr.field.session.toSessionPictureJson
import com.minimappr.field.transport.FieldLanTransportCounters
import kotlin.math.PI
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** Pure live-screen models: bearing words, species rows, plot fit, label placement, status strip, SESSION_PICTURE keys. */
class LivePictureModelTest {
    private val selfId = 10u
    private val partnerId = 20u
    private val robinId = 11_173u
    private val humanId = 5_130u
    private val dogId = 2_000u
    private val secondNs = 1_000_000_000L
    private val names = FieldSpeciesNameLookup { labelId ->
        when (labelId) {
            robinId.toInt() -> BirdnetV3Label("x", "Turdus migratorius", "American Robin", "Aves")
            humanId.toInt() -> BirdnetV3Label("h", "Homo sapiens", "Human", "Mammalia")
            dogId.toInt() -> BirdnetV3Label("d", "Canis familiaris", "Dog", "Mammalia")
            else -> null
        }
    }
    private val configuration = FieldLiveViewConfiguration()

    private fun node(id: UInt, isSelf: Boolean, east: Double?, displayName: String? = null) =
        FieldPictureNode(id, isSelf, if (isSelf) "Pixel 7a" else "SM-A037F", true, 1u, east, east?.let { 0.0 }, null, null, displayName)

    private fun bearing(
        thetaRad: Double,
        nearer: UInt?,
        centreNs: Long?,
        sigmaRad: Double = 0.05,
        label: UInt = robinId,
        callId: ULong = 1u,
    ) = FieldPictureCoupleBearing(
        callId = callId, islandId = 1u, nodeA = selfId, nodeB = partnerId, tdoaS = 0.003, tdoaSigmaS = 0.0001, baselineM = 1.5,
        baselineSigmaM = 0.02, coneAngleRad = thetaRad, coneSigmaRad = sigmaRad, nearerNode = nearer, labelId = label, score = 0.8f,
        birdEntityId = 7u, contributingOnsetFrames = 4u, centreReferenceS = 1.0, centreSessionTimeNs = centreNs,
        callOnsetSessionTimeNs = centreNs, firstDetectedOnsetOffsetS = 0.26,
        hyperbolaPoints = listOf(FieldCouplePoint(1.0, 1.0), FieldCouplePoint(3.0, 4.0)), eventLogSequence = 3u,
    )

    private fun detection(node: UInt, sessionNs: Long?, score: Float, label: UInt = robinId, callId: ULong? = 1u) = FieldPictureDetection(
        nodeId = node, localSequence = 1u, labelId = label, score = score, species = listOf(FieldSpeciesScore(label, score)),
        windowFirstDeviceSampleIndex = 48_000u, windowSampleCount = 144_000u, sessionTimeNs = sessionNs, referenceTimeS = 1.0,
        stage1ContrastDb = 12f, eventLogSequence = 2u, callId = callId, anchorOnsetSessionTimeNs = sessionNs?.plus(secondNs / 2),
    )

    @Suppress("LongParameterList")
    private fun call(
        callId: ULong,
        onsetNs: Long?,
        score: Float,
        heardBy: List<UInt>,
        label: UInt = robinId,
        bearingCallId: ULong? = null,
        windowCount: UInt = 1u,
    ) = FieldPictureCall(
        callId = callId, labelId = label, bestScore = score, heardByNodeIds = heardBy, detectionCount = windowCount,
        onsetReferenceS = null, onsetSessionTimeNs = onsetNs, localizable = true, coupleBearingCallId = bearingCallId,
    )

    private fun picture(
        bearings: List<FieldPictureCoupleBearing>,
        detections: List<FieldPictureDetection>,
        calls: List<FieldPictureCall> = emptyList(),
        partnerDisplayName: String? = null,
    ) = FieldSessionPicture(
        sessionTimeNs = 100 * secondNs, ownNodeId = selfId, hostNodeId = selfId, eventLogHeadSequence = 5u,
        nodes = listOf(node(selfId, true, 0.0), node(partnerId, false, 1.5, partnerDisplayName)), entities = emptyList(),
        coupleBearings = bearings, recentDetections = detections, calls = calls,
    )

    @Test
    fun bearingTextNamesTheNearerEndAndTheOffLineAngle() {
        val p = picture(emptyList(), emptyList())
        assertEquals("40° off the line, SM-A037F's end (±3°)", p.coupleBearingText(bearing(40 * PI / 180, partnerId, null), configuration))
        assertEquals("30° off the line, this phone's end (±3°)", p.coupleBearingText(bearing(150 * PI / 180, selfId, null), configuration))
        assertEquals("broadside to the line (±3°)", p.coupleBearingText(bearing(PI / 2, null, null), configuration))
        // At or below the along-the-line threshold the angle is not quoted.
        assertEquals("along the line, past SM-A037F (±3°)", p.coupleBearingText(bearing(4 * PI / 180, partnerId, null), configuration))
        assertEquals("along the line past this phone (±3°)", p.shortCoupleBearingText(bearing(178 * PI / 180, selfId, null), configuration))
    }

    @Test
    fun speciesRowsMergePhonesAndAttachTheMatchingBearing() {
        val p = picture(
            listOf(bearing(40 * PI / 180, partnerId, 96 * secondNs, callId = 2u)),
            emptyList(),
            listOf(call(1u, 90 * secondNs, 0.6f, listOf(selfId)), call(2u, 96 * secondNs, 0.8f, listOf(partnerId), bearingCallId = 2u)),
        )
        val row = p.speciesRows(names, configuration).single()
        assertEquals("American Robin", row.commonName)
        assertEquals(2, row.callCount)
        assertEquals("2 calls", row.callCountText())
        assertEquals(listOf("this phone", "SM-A037F"), row.heardBy)
        assertEquals(4.0, row.ageSeconds)
        assertEquals(0.8f, row.bestScore)
        assertNotNull(row.bearingText)
        assertEquals(NotificationSpeciesSummary("American Robin 0.8", "40° toward SM-A037F (±3°)", 96 * secondNs), p.notificationSpecies(names, configuration))
        val stale = picture(
            listOf(bearing(0.7, partnerId, 10 * secondNs)),
            emptyList(),
            listOf(call(1u, 10 * secondNs, 0.6f, listOf(selfId), bearingCallId = 1u), call(2u, 96 * secondNs, 0.6f, listOf(selfId))),
        )
        assertNull(stale.speciesRows(names, configuration).single().bearingText, "a bearing outside the match window is not this call's")
    }

    @Test
    fun speciesRowsCountCallsNotWindowsAndJoinTheBearingByCallId() {
        // Two overlapping windows on each phone, all one host call: one call, not four.
        val oneCallFourWindows = listOf(
            detection(selfId, 50 * secondNs, 0.7f, callId = 7u), detection(selfId, 51 * secondNs, 0.6f, callId = 7u),
            detection(partnerId, 50 * secondNs, 0.8f, callId = 7u), detection(partnerId, 51 * secondNs, 0.5f, callId = 7u),
        )
        // Same label and a later centre than call 7's own bearing, but no call names it: a time/label
        // match would pick it, the call-id join must not.
        val ownBearing = bearing(0.8, partnerId, 50 * secondNs, sigmaRad = 0.10, callId = 7u)
        val unlinkedBearing = bearing(0.3, partnerId, 52 * secondNs, sigmaRad = 0.02, callId = 99u)
        val p = picture(
            listOf(ownBearing, unlinkedBearing),
            oneCallFourWindows,
            listOf(call(7u, 50 * secondNs, 0.8f, listOf(selfId, partnerId), bearingCallId = 7u, windowCount = 4u)),
        )
        val row = p.speciesRows(names, configuration).single()
        assertEquals(1, row.callCount)
        assertEquals("1 call", row.callCountText())
        assertEquals(listOf("this phone", "SM-A037F"), row.heardBy)
        assertEquals(p.coupleBearingText(ownBearing, configuration), row.bearingText)
        assertTrue(row.bearingText!!.contains("±6°"))
    }

    @Test
    fun anchorlessCallIsAgedFromItsFirstWindow() {
        val p = picture(emptyList(), listOf(detection(selfId, 92 * secondNs, 0.7f, callId = 3u), detection(selfId, 90 * secondNs, 0.6f, callId = 3u)),
            listOf(call(3u, onsetNs = null, score = 0.7f, heardBy = listOf(selfId), windowCount = 2u)))
        assertEquals(10.0, p.speciesRows(names, configuration).single().ageSeconds)
    }

    @Test
    fun phoneNamePrefersTheUserSetDisplayName() {
        assertEquals("Back garden", picture(emptyList(), emptyList(), partnerDisplayName = "Back garden").phoneName(partnerId))
        assertEquals("SM-A037F", picture(emptyList(), emptyList(), partnerDisplayName = "  ").phoneName(partnerId), "blank falls back to the model")
        assertEquals("this phone", picture(emptyList(), emptyList()).copy(
            nodes = listOf(node(selfId, true, 0.0, displayName = "Mine"), node(partnerId, false, 1.5)),
        ).phoneName(selfId), "self is always \"this phone\"")
        assertEquals("partner", picture(emptyList(), emptyList()).phoneName(99u))
    }

    @Test
    fun plotFitsTheBaselineAndPicksANiceScaleBar() {
        val model = assertNotNull(picture(listOf(bearing(0.7, partnerId, null)), emptyList()).relativePlotModel(configuration, names))
        assertEquals(selfId, model.nodeA)
        assertEquals(1.5, model.baselineM)
        assertEquals(configuration.plotMinimumHalfWidthBaselines * 1.5, model.halfWidthM)
        assertEquals(2.0, model.scaleBarM)
        assertEquals(false, model.mirrorHorizontally, "this phone is node A, already on the left")
        val partnerView = picture(listOf(bearing(0.7, partnerId, null)), emptyList()).copy(ownNodeId = partnerId)
        assertEquals(true, assertNotNull(partnerView.relativePlotModel(configuration, names)).mirrorHorizontally, "node B's own phone is flipped onto the left")
        assertEquals(listOf(1.0, 2.0, 5.0, 0.5), listOf(1.4, 2.0, 9.9, 0.7).map(::niceScaleBarLength))
        val solo = FieldSessionPicture(1L, selfId, selfId, 0u, listOf(node(selfId, true, null)), emptyList(), emptyList(), emptyList(), emptyList())
        assertNull(solo.relativePlotModel(configuration, names))
    }

    @Test
    fun sessionPictureJsonCarriesTheScorerKeys() {
        val json = picture(
            listOf(bearing(0.7, partnerId, 95 * secondNs)),
            listOf(detection(partnerId, 96 * secondNs, 0.8f)),
            listOf(call(1u, 95 * secondNs, 0.8f, listOf(selfId, partnerId), bearingCallId = 1u, windowCount = 3u)),
            partnerDisplayName = "Back garden",
        ).toSessionPictureJson(classifier = null, names = names)
        listOf(
            "\"self_node_id\":10", "\"session_time_ns\":100000000000", "\"node_a\":10", "\"node_b\":20", "\"cone_angle_rad\":0.7",
            "\"nearer_node\":20", "\"session_time_ns\":95000000000", "\"session_time_ns\":96000000000", "\"common_name\":\"American Robin\"",
            "\"label_id\":11173", "\"classifier\":null", "\"display_name\":\"Back garden\"",
            // Round-2 call keys (scripts/field_app/session_picture_parsing.py).
            "\"couple_bearings\":[{", "\"recent_detections\":[{", "\"calls\":[{\"call_id\":1,\"label_id\":11173",
            "\"best_score\":0.8", "\"node_ids\":[10,20]", "\"detection_count\":3", "\"onset_session_time_ns\":95000000000",
            "\"localizable\":true", "\"bearing_call_id\":1", "\"call_onset_session_time_ns\":95000000000",
            "\"first_detected_onset_offset_s\":0.26", "\"anchor_onset_session_time_ns\":96500000000",
        ).forEach { key -> assertTrue(json.contains(key), "$key missing from $json") }
        assertTrue(json.contains("\"stage1_contrast_db\":12.0,\"call_id\":1"), "detection call_id missing from $json")
    }

    @Test
    fun plotDrawsEveryHostBearingWithoutClientSideMerging() {
        // Two same-label bearings close in time are two host calls now; the plot no longer folds them.
        val first = bearing(0.9, partnerId, 50 * secondNs, sigmaRad = 0.30, callId = 1u)
        val second = bearing(0.8, partnerId, 51 * secondNs, sigmaRad = 0.10, callId = 2u)
        val model = assertNotNull(picture(listOf(first, second), emptyList()).relativePlotModel(configuration, names))
        assertEquals(listOf(0.10, 0.30), model.cones.map { it.coneSigmaRad })
    }

    @Test
    fun plotDrawsOnlyTheNewestFewWithTheLabelOnTheNewest() {
        val bearings = (0 until 6).map { index -> bearing(0.5 + index * 0.1, partnerId, (10 + 10 * index) * secondNs) }
        val cones = assertNotNull(picture(bearings, emptyList()).relativePlotModel(configuration, names)).cones
        assertEquals(configuration.plotMaximumCoupleBearingCount, cones.size)
        assertEquals(listOf(0, 1, 2), cones.map { it.ageRank })
        assertEquals(1.0, cones.first().coneAngleRad, 1e-9)
        assertEquals(listOf("American Robin", null, null), cones.map { it.newestSpeciesLabel })
        assertEquals("American Ro…", "American Robin".truncatedWithEllipsis(12))
    }

    @Test
    fun largeSigmaIsDirectionUnclearAndDrawnWithoutAWedge() {
        val p = picture(emptyList(), emptyList())
        val wide = bearing(40 * PI / 180, partnerId, null, sigmaRad = 40 * PI / 180)
        assertTrue(wide.hasLargeSigma(configuration))
        assertFalse(bearing(0.7, partnerId, null, sigmaRad = 30 * PI / 180).hasLargeSigma(configuration))
        assertEquals("direction unclear (±40°)", p.coupleBearingText(wide, configuration))
        assertEquals("direction unclear (±40°)", p.shortCoupleBearingText(wide, configuration))
        assertTrue(assertNotNull(picture(listOf(wide), emptyList()).relativePlotModel(configuration, names)).cones.single().hasLargeSigma)
    }

    @Test
    fun nonBirdLabelsAreOtherSoundsAndNeverReachTheNotification() {
        val p = picture(
            emptyList(),
            emptyList(),
            listOf(
                call(1u, 80 * secondNs, 0.7f, listOf(selfId)),
                call(2u, 90 * secondNs, 0.4f, listOf(partnerId), label = dogId),
                call(3u, 95 * secondNs, 0.3f, listOf(partnerId), label = humanId),
            ),
        )
        val rows = p.speciesRows(names, configuration)
        assertEquals(listOf("Human", "Dog", "American Robin"), rows.map { it.commonName })
        assertEquals(listOf(FieldSoundCategory.OTHER_SOUND, FieldSoundCategory.OTHER_SOUND, FieldSoundCategory.BIRD), rows.map { it.category })
        assertTrue(rows.first().isHumanVoice)
        assertEquals("American Robin 0.7", p.notificationSpecies(names, configuration)?.title)
        assertEquals("heard by this phone", p.notificationSpecies(names, configuration)?.text)
        val onlyHuman = picture(emptyList(), emptyList(), listOf(call(1u, 95 * secondNs, 0.3f, listOf(partnerId), label = humanId)))
        assertNull(onlyHuman.notificationSpecies(names, configuration))
        val unnamed = picture(emptyList(), emptyList(), listOf(call(1u, 95 * secondNs, 0.3f, listOf(partnerId), label = 9_999u)))
        assertEquals(FieldSoundCategory.UNKNOWN, unnamed.speciesRows(names, configuration).single().category)
        assertNull(unnamed.notificationSpecies(names, configuration), "an unnamed label could be a voice")
    }

    @Test
    fun phoneLabelsGoOutwardAtAShortBaselineAndStackWhenTheEdgeIsNear() {
        fun input(phoneA: Float, phoneB: Float, width: Float = 1000f) = PhoneLabelLayoutInput(
            phoneAXPx = phoneA, phoneBXPx = phoneB, baselineYPx = 500f, labelAWidthPx = 160f, labelBWidthPx = 140f, labelHeightPx = 30f,
            canvasWidthPx = width, canvasHeightPx = 1000f, dotClearancePx = 20f, edgeMarginPx = 8f,
        )
        val short = placePhoneLabels(input(470f, 530f))
        assertFalse(short.stackedAboveAndBelow)
        assertTrue(short.labelA.xPx + 160f <= 470f - 20f, "A's label ends left of A's dot")
        assertTrue(short.labelB.xPx >= 530f + 20f, "B's label starts right of B's dot")
        val nearEdges = placePhoneLabels(input(60f, 950f))
        assertTrue(nearEdges.stackedAboveAndBelow)
        assertTrue(nearEdges.labelA.yPx + 30f <= 500f && nearEdges.labelB.yPx >= 500f, "A above, B below")
        listOf(nearEdges.labelA.xPx to 160f, nearEdges.labelB.xPx to 140f).forEach { (left, width) ->
            assertTrue(left >= 8f && left + width <= 1000f - 8f, "label inside the canvas")
        }
    }

    @Test
    fun statusStripIsCompactAndNamesProblemsPlainly() {
        val p = picture(listOf(bearing(0.7, partnerId, null)), emptyList())
        val connected = FieldSessionStatus(transport = FieldLanTransportCounters(connectedPeerCount = 1), isHost = true, picture = p)
        val missing = FieldClassifierStatus(availability = FieldClassifierAvailability.ModelMissing(listOf("model.onnx")))
        val lines = liveStatusLines(connected, classifier = missing, solo = false)
        assertEquals(listOf("Partner ✓", "Clock not aligned yet", "1.5 m apart"), lines[0].map { it.text })
        assertTrue(lines[1].single().isProblem, "no model is a problem")
        val lost = liveStatusLines(connected.copy(transport = FieldLanTransportCounters()), classifier = null, solo = false)
        assertEquals(StatusSegment("Partner lost", isProblem = true), lost[0][0])
        assertEquals(1, liveStatusLines(null, classifier = null, solo = true).size, "solo has no pair line")
        val starting = liveStatusLines(null, classifier = null, solo = false).flatten()
        assertEquals(listOf("Starting session…", "BirdNET starting…"), starting.map { it.text }, "no role, peer or model verdict before the service is up")
        assertTrue(starting.none { it.isProblem })
    }

    @Test
    fun phoneModelsAreTidiedForDisplayOnly() {
        assertEquals("Pixel 7a", displayPhoneModel("pixel_7a"))
        assertEquals("SM-A037F", displayPhoneModel("sm-a037f"))
    }
}
