package com.minimappr.field.ui.live

import com.minimappr.field.classify.FieldRegionalCheckState
import com.minimappr.field.classify.FieldRegionalLikelihood
import com.minimappr.field.classify.FieldRegionalPicture
import com.minimappr.field.classify.birdnetRowOfSessionLabelId
import com.minimappr.field.location.FieldStoredLocationFix
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.FieldSessionStatus
import com.minimappr.field.session.toSessionPictureJson
import com.minimappr.field.ui.live.LiveTestPictures.SECOND_NS
import com.minimappr.field.ui.live.LiveTestPictures.call
import com.minimappr.field.classify.FieldClassifierModelIds
import com.minimappr.field.classify.FieldSessionLabelNameLookup
import com.minimappr.field.ffi.sessionLabelId
import com.minimappr.field.ui.live.LiveTestPictures.picture
import com.minimappr.field.ui.live.LiveTestPictures.robinId
import com.minimappr.field.ui.live.LiveTestPictures.selfId
import com.minimappr.field.ui.live.LiveTestPictures.wrenId
import com.minimappr.field.ui.notificationSpecies
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** "Unusual here" flagging (muted, sorted below, notification) and the best · last score text. */
class LiveRegionalAndScoreTest {
    private val configuration = LiveTestPictures.liveViewConfiguration

    // Real session label ids (BirdNET space), resolved through the label-space-aware lookup as on a phone.
    private val robin = sessionLabelId(FieldClassifierModelIds.BIRDNET, robinId)
    private val wren = sessionLabelId(FieldClassifierModelIds.BIRDNET, wrenId)
    private val names = FieldSessionLabelNameLookup(LiveTestPictures.names, yamnetClassMap = null, droneHeadLabels = null)

    /** Robin likely, wren unlikely (BirdNET label space: session id == row). */
    private val regional = FieldRegionalPicture(
        FieldRegionalCheckState.ACTIVE, 48, 0.03f, FieldStoredLocationFix(44.987, -93.258, 1_500f, 0L, true),
        FloatArray(wrenId.toInt() + 1) { Float.NaN }.also {
            it[robinId.toInt()] = 0.99f
            it[wrenId.toInt()] = 0.001f
        },
        ::birdnetRowOfSessionLabelId,
    )

    // Wren is newest, so without flagging it would lead the list.
    private val robinThenWren = picture(
        emptyList(), emptyList(),
        listOf(call(1u, 80 * SECOND_NS, 0.7f, listOf(selfId), label = robin), call(2u, 90 * SECOND_NS, 0.6f, listOf(selfId), label = wren)),
    )

    private fun screen(picture: com.minimappr.field.ffi.FieldSessionPicture, regionalPicture: FieldRegionalPicture) = liveScreenModel(
        FieldServiceStatus(mode = FieldServiceMode.CAPTURE, session = FieldSessionStatus(isHost = true, picture = picture), speciesNames = names, regional = regionalPicture),
        configuration, LiveTestPictures.screenConfiguration, LiveEntityPositionUncertaintyReader.FROM_PICTURE,
    )

    @Test
    fun unlikelySpeciesAreMutedAndListedBelowLikelyOnes() {
        val flagged = screen(robinThenWren, regional).birdCards
        assertEquals(listOf("American Robin", "House Wren"), flagged.map { it.commonName })
        assertEquals(listOf(false, true), flagged.map { it.unlikelyHere })
        val unflagged = screen(robinThenWren, FieldRegionalPicture.INACTIVE).birdCards
        assertEquals(listOf("House Wren", "American Robin"), unflagged.map { it.commonName }, "inactive check: newest first, nothing muted")
        assertTrue(unflagged.none { it.unlikelyHere })
    }

    @Test
    fun sortingKeepsNewestFirstWithinEachGroupAndTheCapAppliesAfter() {
        val cap = configuration.speciesListMaximumRowCount
        // `cap` unnamed labels (UNKNOWN: listed with birds, never flagged), then the unlikely wren as the newest call.
        val unnamedCalls = (0 until cap).map { index -> call((index + 1).toULong(), (10L + index) * SECOND_NS, 0.5f, listOf(selfId), label = sessionLabelId(FieldClassifierModelIds.BIRDNET, (9_000 + index).toUInt())) }
        val calls = unnamedCalls + call(100u, 90 * SECOND_NS, 0.6f, listOf(selfId), label = wren)
        val rows = picture(emptyList(), emptyList(), calls).speciesRows(names, configuration, regional)
        assertEquals(FieldRegionalLikelihood.UNLIKELY, rows.first().regionalLikelihood, "newest row before sorting")
        val cards = screen(picture(emptyList(), emptyList(), calls), regional).birdCards
        assertEquals(cap, cards.size)
        assertFalse(cards.any { it.unlikelyHere }, "sorted below, the wren falls past the cap")
        assertEquals((cap - 1 downTo 0).map { "label ${sessionLabelId(FieldClassifierModelIds.BIRDNET, (9_000 + it).toUInt())}" }, cards.map { it.commonName }, "newest first within the likely group")
    }

    @Test
    fun theNotificationPrefersALikelyBirdAndMarksAnUnusualOne() {
        assertEquals("American Robin 0.7", robinThenWren.notificationSpecies(names, configuration, regional)?.title)
        val onlyWren = picture(emptyList(), emptyList(), listOf(call(1u, 90 * SECOND_NS, 0.6f, listOf(selfId), label = wren)))
        assertEquals("House Wren 0.6 (unusual here)", onlyWren.notificationSpecies(names, configuration, regional)?.title)
        assertEquals("House Wren 0.6", onlyWren.notificationSpecies(names, configuration)?.title)
    }

    @Test
    fun scoreTextShowsBestAndLastOrOneNumberWhenTheyMatch() {
        val twoCalls = picture(
            emptyList(), emptyList(),
            listOf(call(1u, 80 * SECOND_NS, 0.92f, listOf(selfId), label = robin), call(2u, 90 * SECOND_NS, 0.52f, listOf(selfId), label = robin)),
        )
        val card = screen(twoCalls, FieldRegionalPicture.INACTIVE).birdCards.single()
        assertEquals("0.92 best · 0.52 last", card.confidenceText())
        val single = screen(picture(emptyList(), emptyList(), listOf(call(1u, 80 * SECOND_NS, 0.7f, listOf(selfId), label = robin))), FieldRegionalPicture.INACTIVE)
        assertEquals("0.7", single.birdCards.single().confidenceText())
        // The newest call is the best one: one number.
        val newestBest = screen(
            picture(emptyList(), emptyList(), listOf(call(1u, 80 * SECOND_NS, 0.5f, listOf(selfId), label = robin), call(2u, 90 * SECOND_NS, 0.8f, listOf(selfId), label = robin))),
            FieldRegionalPicture.INACTIVE,
        )
        assertEquals("0.8", newestBest.birdCards.single().confidenceText())
    }

    @Test
    fun sessionPictureJsonCarriesRegionalVerdicts() {
        val json = robinThenWren.toSessionPictureJson(classifier = null, names = names, regional = regional)
        assertTrue(json.contains("\"regional_likelihood\":\"unlikely\",\"occurrence\":0.001}"), json)
        assertTrue(json.contains("\"regional_likelihood\":\"likely\",\"occurrence\":0.99}"), json)
        val inactive = robinThenWren.toSessionPictureJson(classifier = null, names = names)
        assertTrue(inactive.contains("\"regional_likelihood\":\"unknown\",\"occurrence\":null"), inactive)
        assertFalse(inactive.contains("\"unlikely\""))
    }
}
