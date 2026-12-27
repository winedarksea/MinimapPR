package com.minimappr.field.ui.live

import com.minimappr.field.classify.FieldChainMemberClassifierStatus
import com.minimappr.field.classify.FieldClassifierAvailability
import com.minimappr.field.classify.FieldClassifierStatus
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.session.FieldSessionStatus
import com.minimappr.field.session.toSessionPictureJson
import com.minimappr.field.transport.FieldLanTransportCounters
import com.minimappr.field.ui.NotificationSpeciesSummary
import com.minimappr.field.ui.displayPhoneModel
import com.minimappr.field.ui.live.LiveTestPictures.SECOND_NS
import com.minimappr.field.ui.live.LiveTestPictures.bearing
import com.minimappr.field.ui.live.LiveTestPictures.call
import com.minimappr.field.ui.live.LiveTestPictures.detection
import com.minimappr.field.ui.live.LiveTestPictures.dogId
import com.minimappr.field.ui.live.LiveTestPictures.humanId
import com.minimappr.field.ui.live.LiveTestPictures.names
import com.minimappr.field.ui.live.LiveTestPictures.node
import com.minimappr.field.ui.live.LiveTestPictures.partnerId
import com.minimappr.field.ui.live.LiveTestPictures.picture
import com.minimappr.field.ui.live.LiveTestPictures.sceneOf
import com.minimappr.field.ui.live.LiveTestPictures.selfId
import com.minimappr.field.ui.live.LiveTestPictures.thirdId
import com.minimappr.field.ui.live.LiveTestPictures.syncStatus
import com.minimappr.field.ui.phoneName
import com.minimappr.field.ui.theme.FieldStatusTone
import kotlin.math.PI
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * Pure live-screen models migrated from the two-phone plot: bearing words,
 * species rows, scene fit for a pair, label placement, status line and
 * chips, SESSION_PICTURE keys.
 */
class LivePictureModelTest {
    private val configuration = LiveTestPictures.liveViewConfiguration

    /** The original fixture without a solved layout: a synthesized pair. */
    private fun unlaidPair() = listOf(node(selfId, true, null), node(partnerId, false, null))

    @Test
    fun aDirectionIsSaidByThePhonesPeopleSeeWithTheAngleApart() {
        val p = picture(emptyList(), emptyList(), partnerDisplayName = "Sam's phone")
        fun direction(degrees: Double, nearer: UInt?) = p.coupleDirectionText(bearing(degrees * PI / 180, nearer, null), configuration)
        assertEquals(LiveDirectionText("nearer Sam's phone than this one, either side of the line", "40° off the line, ±3°"), direction(40.0, partnerId))
        assertEquals(LiveDirectionText("nearer this phone than Sam's phone, either side of the line", "30° off the line, ±3°"), direction(150.0, selfId))
        assertEquals(LiveDirectionText("roughly as near to Sam's phone as to this one, either side of the line", "90° off the line, ±3°"), direction(90.0, null))
        // At or below the along-the-line threshold there are no two sides.
        assertEquals("at or beyond Sam's phone, straight along the line from this one", direction(4.0, partnerId).words)
        assertEquals("at or beyond this phone, straight along the line from Sam's phone", direction(178.0, selfId).words)
    }

    @Test
    fun aThirdPhoneHearsWhichPairADirectionIsFrom() {
        val p = picture(
            emptyList(), emptyList(),
            nodes = listOf(node(selfId, true, 0.0, 5.0), node(partnerId, false, 1.5, 0.0, displayName = "Sam's phone"), node(thirdId, false, 0.0, 0.0)),
        )
        fun words(degrees: Double, nearer: UInt?) =
            p.coupleDirectionText(bearing(degrees * PI / 180, nearer, null, nodeA = thirdId, nodeB = partnerId), configuration).words
        assertEquals("nearer Sam's phone than Pixel 3a, either side of the line", words(40.0, partnerId))
        assertEquals("at or beyond Pixel 3a, straight along the line from Sam's phone", words(178.0, thirdId))
        assertEquals("roughly as near to Pixel 3a as to Sam's phone, either side of the line", words(90.0, null))
    }

    @Test
    fun speciesRowsMergePhonesAndAttachTheMatchingBearing() {
        val p = picture(
            listOf(bearing(40 * PI / 180, partnerId, 96 * SECOND_NS, callId = 2u)),
            emptyList(),
            listOf(call(1u, 90 * SECOND_NS, 0.6f, listOf(selfId)), call(2u, 96 * SECOND_NS, 0.8f, listOf(partnerId), bearingCallId = 2u)),
        )
        val row = p.speciesRows(names, configuration).single()
        assertEquals("American Robin", row.commonName)
        assertEquals(2, row.callCount)
        assertEquals("2 calls", row.callCountText())
        assertEquals(listOf("this phone", "SM-A037F"), row.heardBy)
        assertEquals(listOf(partnerId), row.newestCallHeardByNodeIds)
        assertEquals(4.0, row.ageSeconds)
        assertEquals(0.8f, row.bestScore)
        assertNotNull(row.direction)
        assertEquals(NotificationSpeciesSummary("American Robin 0.8", "nearer SM-A037F than this one, either side of the line", callId = 2u, newestCallSessionTimeNs = 96 * SECOND_NS), p.notificationSpecies(names, configuration))
        val stale = picture(
            listOf(bearing(0.7, partnerId, 10 * SECOND_NS)),
            emptyList(),
            listOf(call(1u, 10 * SECOND_NS, 0.6f, listOf(selfId), bearingCallId = 1u), call(2u, 96 * SECOND_NS, 0.6f, listOf(selfId))),
        )
        assertNull(stale.speciesRows(names, configuration).single().direction, "a bearing outside the match window is not this call's")
    }

    @Test
    fun speciesRowsCountCallsNotWindowsAndJoinTheBearingByCallId() {
        // Two overlapping windows on each phone, all one host call: one call, not four.
        val oneCallFourWindows = listOf(
            detection(selfId, 50 * SECOND_NS, 0.7f, callId = 7u), detection(selfId, 51 * SECOND_NS, 0.6f, callId = 7u),
            detection(partnerId, 50 * SECOND_NS, 0.8f, callId = 7u), detection(partnerId, 51 * SECOND_NS, 0.5f, callId = 7u),
        )
        // Same label and a later centre than call 7's own bearing, but no call names it: a time/label
        // match would pick it, the call-id join must not.
        val ownBearing = bearing(0.8, partnerId, 50 * SECOND_NS, sigmaRad = 0.10, callId = 7u)
        val unlinkedBearing = bearing(0.3, partnerId, 52 * SECOND_NS, sigmaRad = 0.02, callId = 99u)
        val p = picture(
            listOf(ownBearing, unlinkedBearing),
            oneCallFourWindows,
            listOf(call(7u, 50 * SECOND_NS, 0.8f, listOf(selfId, partnerId), bearingCallId = 7u, windowCount = 4u)),
        )
        val row = p.speciesRows(names, configuration).single()
        assertEquals(1, row.callCount)
        assertEquals("1 call", row.callCountText())
        assertEquals(listOf("this phone", "SM-A037F"), row.heardBy)
        assertEquals(p.coupleDirectionText(ownBearing, configuration), row.direction)
        assertTrue("±6°" in row.direction!!.numbers!!)
    }

    @Test
    fun anchorlessCallIsAgedFromItsFirstWindow() {
        val p = picture(emptyList(), listOf(detection(selfId, 92 * SECOND_NS, 0.7f, callId = 3u), detection(selfId, 90 * SECOND_NS, 0.6f, callId = 3u)),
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
    fun pairSceneFitsTheBaselineAndPicksANiceScaleBar() {
        val scene = sceneOf(picture(listOf(bearing(0.7, partnerId, null)), emptyList(), nodes = unlaidPair()))
        assertEquals(LiveSceneFrameKind.SYNTHESIZED_PAIR, scene.frameKind)
        assertEquals(listOf(LiveScenePoint(0.0, 0.0), LiveScenePoint(1.5, 0.0)), scene.phones.map { it.position }, "this phone at the origin, partner on +x")
        assertEquals(configuration.plotMinimumHalfWidthBaselines * 1.5, scene.viewHalfExtentMeters)
        assertEquals(2.0, scene.scaleBarMeters)
        // Node B's own view: still this phone at the origin (was mirrorHorizontally on the old plot).
        val partnerView = picture(listOf(bearing(0.7, partnerId, null)), emptyList(), nodes = unlaidPair()).copy(ownNodeId = partnerId)
        val partnerScene = sceneOf(partnerView)
        assertEquals(partnerId, partnerScene.phones.single { it.position == LiveScenePoint(0.0, 0.0) }.nodeId)
        assertEquals(listOf(1.0, 2.0, 5.0, 0.5), listOf(1.4, 2.0, 9.9, 0.7).map(::niceScaleBarLength))
        val solo = FieldSessionPicture(1L, selfId, selfId, 0u, listOf(node(selfId, true, null)), emptyList(), emptyList(), emptyList(), emptyList())
        assertEquals(LiveSceneFrameKind.SINGLE_PHONE, sceneOf(solo).frameKind)
    }

    @Test
    fun sessionPictureJsonCarriesTheScorerKeys() {
        val json = picture(
            listOf(bearing(0.7, partnerId, 95 * SECOND_NS)),
            listOf(detection(partnerId, 96 * SECOND_NS, 0.8f)),
            listOf(call(1u, 95 * SECOND_NS, 0.8f, listOf(selfId, partnerId), bearingCallId = 1u, windowCount = 3u)),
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
    fun sceneDrawsEveryHostBearingWithoutClientSideMerging() {
        // Two same-label bearings close in time are two host calls; the scene does not fold them.
        val first = bearing(0.9, partnerId, 50 * SECOND_NS, sigmaRad = 0.30, callId = 1u)
        val second = bearing(0.8, partnerId, 51 * SECOND_NS, sigmaRad = 0.10, callId = 2u)
        val scene = sceneOf(picture(listOf(first, second), emptyList(), nodes = unlaidPair()))
        assertEquals(listOf(0.10, 0.30), scene.directions.map { it.sigmaRad })
    }

    @Test
    fun sceneDrawsOnlyTheNewestFewWithTheLabelOnTheNewest() {
        val bearings = (0 until 6).map { index -> bearing(0.5 + index * 0.1, partnerId, (10 + 10 * index) * SECOND_NS) }
        val directions = sceneOf(picture(bearings, emptyList(), nodes = unlaidPair())).directions
        assertEquals(configuration.plotMaximumCoupleBearingCount, directions.size)
        assertEquals(listOf(0, 1, 2), directions.map { it.ageRank })
        // Axis this phone → partner is +x, so the newest θ = 1.0 gives rays at ±1.0.
        assertEquals(1.0, directions.first().rayAnglesRad[0], 1e-9)
        assertEquals(-1.0, directions.first().rayAnglesRad[1], 1e-9)
        assertEquals(listOf("American Robin", null, null), directions.map { it.label })
        assertEquals("American Ro…", "American Robin".truncatedWithEllipsis(12))
    }

    @Test
    fun largeSigmaIsDirectionUnclearAndDrawnWithoutAWedge() {
        val p = picture(emptyList(), emptyList())
        val wide = bearing(40 * PI / 180, partnerId, null, sigmaRad = 40 * PI / 180)
        assertTrue(wide.hasLargeSigma(configuration))
        assertFalse(bearing(0.7, partnerId, null, sigmaRad = 30 * PI / 180).hasLargeSigma(configuration))
        assertEquals(LiveDirectionText("direction unclear", "±40°"), p.coupleDirectionText(wide, configuration))
        val direction = sceneOf(picture(listOf(wide), emptyList(), nodes = unlaidPair())).directions.single()
        assertTrue(direction.isUnclear)
        assertTrue(direction.nearFieldCurves.isEmpty(), "no near-field curve on an unclear bearing")
    }

    @Test
    fun nonBirdLabelsAreOtherSoundsAndNeverReachTheNotification() {
        val p = picture(
            emptyList(),
            emptyList(),
            listOf(
                call(1u, 80 * SECOND_NS, 0.7f, listOf(selfId)),
                call(2u, 90 * SECOND_NS, 0.4f, listOf(partnerId), label = dogId),
                call(3u, 95 * SECOND_NS, 0.3f, listOf(partnerId), label = humanId),
            ),
        )
        val rows = p.speciesRows(names, configuration)
        assertEquals(listOf("Human", "Dog", "American Robin"), rows.map { it.commonName })
        assertEquals(listOf(FieldSoundCategory.OTHER_SOUND, FieldSoundCategory.OTHER_SOUND, FieldSoundCategory.BIRD), rows.map { it.category })
        assertTrue(rows.first().isHumanVoice)
        assertEquals("American Robin 0.7", p.notificationSpecies(names, configuration)?.title)
        assertEquals("heard by this phone", p.notificationSpecies(names, configuration)?.text)
        val onlyHuman = picture(emptyList(), emptyList(), listOf(call(1u, 95 * SECOND_NS, 0.3f, listOf(partnerId), label = humanId)))
        assertNull(onlyHuman.notificationSpecies(names, configuration))
        val unnamed = picture(emptyList(), emptyList(), listOf(call(1u, 95 * SECOND_NS, 0.3f, listOf(partnerId), label = 9_999u)))
        assertEquals(FieldSoundCategory.UNKNOWN, unnamed.speciesRows(names, configuration).single().category)
        assertNull(unnamed.notificationSpecies(names, configuration), "an unnamed label could be a voice")
    }

    @Test
    fun phoneLabelsNeverOverlapAtAShortBaselineAndStayInsideTheCanvas() {
        val bounds = LiveLabelPlacementBounds(canvasWidthPx = 1000f, canvasHeightPx = 1000f, dotClearancePx = 20f, edgeMarginPx = 8f)
        fun label(x: Float, y: Float, width: Float) = LiveLabelRequest(x, y, width, 30f)
        // Three phones a few px apart (a 50 cm triangle in a wide view) and one near the bottom-right edge.
        val requests = listOf(label(480f, 500f, 160f), label(520f, 500f, 140f), label(500f, 470f, 150f), label(990f, 995f, 120f))
        val placed = placeLiveSceneLabels(requests, bounds)
        val rects = requests.zip(placed) { request, topLeft -> floatArrayOf(topLeft.xPx, topLeft.yPx, topLeft.xPx + request.widthPx, topLeft.yPx + request.heightPx) }
        rects.forEachIndexed { index, rect ->
            assertTrue(rect[0] >= 8f && rect[2] <= 992f && rect[1] >= 8f && rect[3] <= 992f, "label $index inside the canvas")
            rects.drop(index + 1).forEach { other ->
                val overlaps = rect[0] < other[2] && other[0] < rect[2] && rect[1] < other[3] && other[1] < rect[3]
                assertFalse(overlaps, "labels overlap: ${rect.toList()} ${other.toList()}")
            }
        }
    }

    @Test
    fun statusLineAndChipsNamePlainlyWhatIsWrong() {
        val p = picture(listOf(bearing(0.7, partnerId, null)), emptyList(), nodes = unlaidPair())
        val connected = FieldSessionStatus(transport = FieldLanTransportCounters(connectedPeerCount = 1), isHost = true, picture = p, sync = syncStatus())
        // BirdNET switched off, drone detection on: chips name the members actually wrong, not the first plan member.
        val missing = FieldClassifierStatus(
            availability = FieldClassifierAvailability.ModelMissing(listOf("yamnet/yamnet.onnx")),
            members = listOf(
                FieldChainMemberClassifierStatus("yamnet", 4u, FieldClassifierAvailability.ModelMissing(listOf("yamnet/yamnet.onnx"))),
                FieldChainMemberClassifierStatus("drone_head", 5u, FieldClassifierAvailability.LoadFailed("truncated")),
            ),
        )
        val scene = sceneOf(p)
        assertEquals("2 phones placed — showing directions. Add a third to locate sounds.", liveStatusLine(connected, scene, solo = false))
        assertEquals("Hosting\u00A0· Wi\u2011Fi", liveSessionTitle(connected))
        assertEquals("Hosting\u00A0· Cellular", liveSessionTitle(connected.copy(sync = syncStatus(transportUnsealed = false))))
        assertEquals(
            listOf(
                LiveProblemChip(LiveProblemKind.MODEL_MISSING, "Drone detection model missing", FieldStatusTone.PROBLEM, "yamnet"),
                LiveProblemChip(LiveProblemKind.MODEL_FAILED, "Drone detection model failed to load", FieldStatusTone.PROBLEM, "drone_head"),
            ),
            liveProblemChips(connected, missing, solo = false),
        )
        val lost = liveProblemChips(connected.copy(transport = FieldLanTransportCounters()), classifier = null, solo = false)
        assertEquals(listOf(LiveProblemKind.CONNECTION_LOST), lost.map { it.kind })
        val warmAndMuted = liveProblemChips(connected.copy(micOnlyForThermal = true, sync = syncStatus(mutedNodeIds = listOf(selfId, partnerId))), null, solo = false)
        assertEquals(listOf(LiveProblemKind.PHONE_WARM, LiveProblemKind.SPEAKER_MUTED, LiveProblemKind.PARTNER_SPEAKER_MUTED), warmAndMuted.map { it.kind })
        assertEquals("SM-A037F: speaker muted or too quiet", warmAndMuted.last().label)
        assertEquals(listOf(LiveProblemKind.SPEAKER_MUTED), liveProblemChips(connected.copy(sync = syncStatus(ownChirpInaudible = true)), null, solo = false).map { it.kind })
        val soloScene = thisPhoneOnlyLiveScene(configuration, LiveTestPictures.screenConfiguration)
        assertEquals(LiveUserFacingText.ONE_PHONE_CANNOT_LOCATE, liveStatusLine(null, soloScene, solo = true))
        assertEquals("Starting session…", liveStatusLine(null, soloScene, solo = false))
        assertTrue(liveProblemChips(null, classifier = null, solo = false).isEmpty(), "no model verdict before the worker is up")
    }

    @Test
    fun phoneModelsAreTidiedForDisplayOnly() {
        assertEquals("Pixel 7a", displayPhoneModel("pixel_7a"))
        assertEquals("SM-A037F", displayPhoneModel("sm-a037f"))
    }
}
