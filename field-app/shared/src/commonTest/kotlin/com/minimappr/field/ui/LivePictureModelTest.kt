package com.minimappr.field.ui

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.classify.BirdnetV3Label
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.ffi.FieldCouplePoint
import com.minimappr.field.ffi.FieldPictureCoupleBearing
import com.minimappr.field.ffi.FieldPictureDetection
import com.minimappr.field.ffi.FieldPictureNode
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.ffi.FieldSpeciesScore
import com.minimappr.field.session.toSessionPictureJson
import kotlin.math.PI
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** Pure live-screen models: bearing words, species rows, plot fit, SESSION_PICTURE keys. */
class LivePictureModelTest {
    private val selfId = 10u
    private val partnerId = 20u
    private val robinId = 11_173u
    private val secondNs = 1_000_000_000L
    private val names = FieldSpeciesNameLookup { labelId ->
        if (labelId == robinId.toInt()) BirdnetV3Label("x", "Turdus migratorius", "American Robin", "Aves") else null
    }
    private val configuration = FieldLiveViewConfiguration()

    private fun node(id: UInt, isSelf: Boolean, east: Double?) =
        FieldPictureNode(id, isSelf, if (isSelf) "Pixel 7a" else "SM-A037F", true, 1u, east, east?.let { 0.0 }, null, null)

    private fun bearing(thetaRad: Double, nearer: UInt?, centreNs: Long?) = FieldPictureCoupleBearing(
        callId = 1u, islandId = 1u, nodeA = selfId, nodeB = partnerId, tdoaS = 0.003, tdoaSigmaS = 0.0001, baselineM = 1.5,
        baselineSigmaM = 0.02, coneAngleRad = thetaRad, coneSigmaRad = 0.05, nearerNode = nearer, labelId = robinId, score = 0.8f,
        birdEntityId = 7u, contributingOnsetFrames = 4u, centreReferenceS = 1.0, centreSessionTimeNs = centreNs,
        hyperbolaPoints = listOf(FieldCouplePoint(1.0, 1.0), FieldCouplePoint(3.0, 4.0)), eventLogSequence = 3u,
    )

    private fun detection(node: UInt, sessionNs: Long?, score: Float) = FieldPictureDetection(
        nodeId = node, localSequence = 1u, labelId = robinId, score = score, species = listOf(FieldSpeciesScore(robinId, score)),
        windowFirstDeviceSampleIndex = 48_000u, windowSampleCount = 144_000u, sessionTimeNs = sessionNs, referenceTimeS = 1.0,
        stage1ContrastDb = 12f, eventLogSequence = 2u,
    )

    private fun picture(bearings: List<FieldPictureCoupleBearing>, detections: List<FieldPictureDetection>) = FieldSessionPicture(
        sessionTimeNs = 100 * secondNs, ownNodeId = selfId, hostNodeId = selfId, eventLogHeadSequence = 5u,
        nodes = listOf(node(selfId, true, 0.0), node(partnerId, false, 1.5)), entities = emptyList(),
        coupleBearings = bearings, recentDetections = detections,
    )

    @Test
    fun bearingTextNamesTheNearerEndAndTheOffLineAngle() {
        val p = picture(emptyList(), emptyList())
        assertEquals("40° off the line, toward SM-A037F's end (±3°), mirror ambiguous", p.coupleBearingText(bearing(40 * PI / 180, partnerId, null)))
        assertEquals("30° off the line, toward this phone's end (±3°), mirror ambiguous", p.coupleBearingText(bearing(150 * PI / 180, selfId, null)))
        assertTrue(p.coupleBearingText(bearing(PI / 2, null, null)).startsWith("broadside"))
    }

    @Test
    fun speciesRowsMergePhonesAndAttachTheMatchingBearing() {
        val p = picture(
            listOf(bearing(40 * PI / 180, partnerId, 95 * secondNs)),
            listOf(detection(selfId, 90 * secondNs, 0.6f), detection(partnerId, 96 * secondNs, 0.8f)),
        )
        val row = p.speciesRows(names, configuration).single()
        assertEquals("American Robin", row.commonName)
        assertEquals(listOf("this phone", "SM-A037F"), row.heardBy)
        assertEquals(4.0, row.ageSeconds)
        assertEquals(0.8f, row.bestScore)
        assertNotNull(row.bearingText)
        assertTrue(row.notificationLine().startsWith("American Robin 0.8 · 40° off the line"), row.notificationLine())
        val stale = picture(listOf(bearing(0.7, partnerId, 10 * secondNs)), listOf(detection(selfId, 96 * secondNs, 0.6f)))
        assertNull(stale.speciesRows(names, configuration).single().bearingText, "a bearing outside the match window is not this call's")
    }

    @Test
    fun plotFitsTheBaselineAndPicksANiceScaleBar() {
        val model = assertNotNull(picture(listOf(bearing(0.7, partnerId, null)), emptyList()).relativePlotModel(configuration))
        assertEquals(selfId, model.nodeA)
        assertEquals(1.5, model.baselineM)
        assertEquals(configuration.plotMinimumHalfWidthBaselines * 1.5, model.halfWidthM)
        assertEquals(2.0, model.scaleBarM)
        assertEquals(listOf(1.0, 2.0, 5.0, 0.5), listOf(1.4, 2.0, 9.9, 0.7).map(::niceScaleBarLength))
        val solo = FieldSessionPicture(1L, selfId, selfId, 0u, listOf(node(selfId, true, null)), emptyList(), emptyList(), emptyList())
        assertNull(solo.relativePlotModel(configuration))
    }

    @Test
    fun sessionPictureJsonCarriesTheScorerKeys() {
        val json = picture(listOf(bearing(0.7, partnerId, 95 * secondNs)), listOf(detection(partnerId, 96 * secondNs, 0.8f)))
            .toSessionPictureJson(classifier = null, names = names)
        listOf(
            "\"self_node_id\":10", "\"session_time_ns\":100000000000", "\"node_a\":10", "\"node_b\":20", "\"cone_angle_rad\":0.7",
            "\"nearer_node\":20", "\"session_time_ns\":95000000000", "\"session_time_ns\":96000000000", "\"common_name\":\"American Robin\"",
            "\"label_id\":11173", "\"classifier\":null",
        ).forEach { key -> assertTrue(json.contains(key), "$key missing from $json") }
    }
}
