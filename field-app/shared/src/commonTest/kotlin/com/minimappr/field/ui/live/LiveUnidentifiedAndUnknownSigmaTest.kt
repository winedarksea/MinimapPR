package com.minimappr.field.ui.live

import com.minimappr.field.ui.live.LiveTestPictures.SECOND_NS
import com.minimappr.field.ui.live.LiveTestPictures.bearing
import com.minimappr.field.ui.live.LiveTestPictures.call
import com.minimappr.field.ui.live.LiveTestPictures.cardsOf
import com.minimappr.field.ui.live.LiveTestPictures.entity
import com.minimappr.field.ui.live.LiveTestPictures.island
import com.minimappr.field.ui.live.LiveTestPictures.liveViewConfiguration
import com.minimappr.field.ui.live.LiveTestPictures.node
import com.minimappr.field.ui.live.LiveTestPictures.partnerId
import com.minimappr.field.ui.live.LiveTestPictures.picture
import com.minimappr.field.ui.live.LiveTestPictures.sceneOf
import com.minimappr.field.ui.live.LiveTestPictures.selfId
import com.minimappr.field.ui.live.LiveTestPictures.thirdId
import com.minimappr.field.ffi.FieldPictureCall
import com.minimappr.field.ffi.FieldPictureEntity
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** Unlabelled shapes are separate sounds; a non-finite bearing σ reads as "unclear" instead of crashing. */
class LiveUnidentifiedAndUnknownSigmaTest {
    private fun triangle(entities: List<FieldPictureEntity>, calls: List<FieldPictureCall>) =
        picture(
            emptyList(), emptyList(), calls,
            nodes = listOf(node(selfId, true, 1.0, 1.0), node(partnerId, false, 1.0, 3.0), node(thirdId, false, 2.0, 2.0)),
            entities = entities,
            islands = listOf(island()),
        )

    @Test
    fun twoUnidentifiedBirdsAreTwoCardsEachHighlightingOnlyItself() {
        val first = entity(1u, east = null, north = null, label = null, bearingFrom = selfId, azimuthRad = 0.0, bearingSigmaRad = 0.1, lastHeardSessionNs = 90 * SECOND_NS, positionCallId = 1u)
        val second = entity(2u, east = null, north = null, label = null, bearingFrom = partnerId, azimuthRad = 1.0, bearingSigmaRad = 0.1, lastHeardSessionNs = 95 * SECOND_NS, positionCallId = 2u)
        val calls = listOf(
            call(1u, 90 * SECOND_NS, 0.4f, listOf(selfId), label = null, birdEntityIds = listOf(1u)),
            call(2u, 95 * SECOND_NS, 0.5f, listOf(partnerId), label = null, birdEntityIds = listOf(2u)),
        )
        val p = triangle(listOf(first, second), calls)
        val scene = sceneOf(p)
        val firstKey = LiveSoundKey.Unidentified(LiveShapeId.BirdEntity(1u))
        val secondKey = LiveSoundKey.Unidentified(LiveShapeId.BirdEntity(2u))
        assertEquals(setOf<LiveSoundKey>(firstKey, secondKey), scene.directions.map { it.soundKey }.toSet())

        val cards = cardsOf(p, scene)
        assertEquals(listOf<LiveSoundKey>(secondKey, firstKey), cards.map { it.soundKey }, "newest first, one card per bird")
        assertTrue(cards.all { it.commonName == "Unidentified sound" }, "nobody knows that it is a bird")
        assertEquals(listOf<LiveShapeId?>(LiveShapeId.BirdEntity(2u)), cards.first().locations.map { it.shapeId })
        assertEquals(listOf(1, 1), cards.map { it.callCount })
        assertEquals(0.5f, cards.first().latestConfidence)
        assertTrue(LiveScreenTestTags.speciesCard(firstKey) != LiveScreenTestTags.speciesCard(secondKey))
    }

    @Test
    fun aNonFiniteFanSigmaIsUnclearAndUnformatted() {
        val nanSigma = entity(1u, east = null, north = null, bearingFrom = selfId, azimuthRad = 0.0, bearingSigmaRad = Double.NaN, lastHeardSessionNs = 90 * SECOND_NS, positionCallId = 1u)
        val p = triangle(listOf(nanSigma), listOf(call(1u, 90 * SECOND_NS, 0.7f, listOf(selfId), birdEntityIds = listOf(1u))))
        val scene = sceneOf(p)
        val fan = scene.directions.single()
        assertTrue(fan.isUnclear)
        assertNull(fan.sigmaRad)
        assertEquals("direction unclear from this phone · 10\u00A0s ago", cardsOf(p, scene).single().locations.single().text())
    }

    @Test
    fun aNonFiniteCoupleSigmaIsWordedUnclear() {
        val p = picture(emptyList(), emptyList())
        for (sigmaRad in listOf(Double.NaN, Double.POSITIVE_INFINITY)) {
            val couple = bearing(0.5, partnerId, 95 * SECOND_NS, sigmaRad = sigmaRad)
            assertEquals("direction unclear", p.coupleBearingText(couple, liveViewConfiguration))
            assertEquals("direction unclear", p.shortCoupleBearingText(couple, liveViewConfiguration))
            assertTrue(couple.hasLargeSigma(liveViewConfiguration))
        }
    }
}
