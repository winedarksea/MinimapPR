package com.minimappr.field.ui.live

import com.minimappr.field.FieldRegionalLikelihoodConfiguration
import com.minimappr.field.classify.FieldRegionalLikelihoodEstimator
import com.minimappr.field.classify.FieldRegionalMark
import com.minimappr.field.classify.FieldRegionalPicture
import com.minimappr.field.classify.birdnetRowOfSessionLabelId
import com.minimappr.field.ffi.FieldSessionRegion
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.FieldSessionStatus
import com.minimappr.field.session.callCaptureTimesNs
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
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** "Unusual here" flagging (muted and marked in place, notification) and the best · last score text. */
class LiveRegionalAndScoreTest {
    private val configuration = LiveTestPictures.liveViewConfiguration

    // Real session label ids (BirdNET space), resolved through the label-space-aware lookup as on a phone.
    private val robin = sessionLabelId(FieldClassifierModelIds.BIRDNET, robinId)
    private val wren = sessionLabelId(FieldClassifierModelIds.BIRDNET, wrenId)
    private val names = FieldSessionLabelNameLookup(LiveTestPictures.names, yamnetClassMap = null, droneHeadLabels = null)

    /** BirdNET label space: session id == row. */
    private val regional = LiveTestPictures.regionWhereWrensAreRare

    // Wren is newest, so it leads the list, flagged or not.
    private val robinThenWren = picture(
        emptyList(), emptyList(),
        listOf(call(1u, 80 * SECOND_NS, 0.7f, listOf(selfId), label = robin), call(2u, 90 * SECOND_NS, 0.8f, listOf(selfId), label = wren)),
    )

    private fun screen(picture: com.minimappr.field.ffi.FieldSessionPicture, regionalPicture: FieldRegionalPicture) = liveScreenModel(
        FieldServiceStatus(mode = FieldServiceMode.CAPTURE, session = FieldSessionStatus(isHost = true, picture = picture, callCaptureTimesNs = picture.callCaptureTimesNs()), speciesNames = names, regional = regionalPicture),
        configuration, LiveTestPictures.screenConfiguration, LiveEntityPositionUncertaintyReader.FROM_PICTURE,
    )

    @Test
    fun unlikelySpeciesAreMarkedAndKeepTheirPlaceByTime() {
        val flagged = screen(robinThenWren, regional).birdCards
        assertEquals(listOf("House Wren", "American Robin"), flagged.map { it.commonName })
        assertEquals(listOf(FieldRegionalMark.UNUSUAL, FieldRegionalMark.NONE), flagged.map { it.regionalMark })
        val unflagged = screen(robinThenWren, FieldRegionalPicture.INACTIVE).birdCards
        assertEquals(flagged.map { it.commonName }, unflagged.map { it.commonName }, "flagging marks, it does not reorder")
        assertTrue(unflagged.all { it.regionalMark == FieldRegionalMark.NONE })
    }

    @Test
    fun theNewestUnlikelyBirdStaysInsideTheRowCapAndTheModelKeepsEveryCard() {
        val cap = configuration.speciesListMaximumRowCount
        // `cap` unnamed labels (UNKNOWN: listed with birds, never flagged), then the unlikely wren as the newest call.
        val unnamedCalls = (0 until cap).map { index -> call((index + 1).toULong(), (10L + index) * SECOND_NS, 0.5f, listOf(selfId), label = sessionLabelId(FieldClassifierModelIds.BIRDNET, (9_000 + index).toUInt())) }
        val calls = unnamedCalls + call(100u, 90 * SECOND_NS, 0.6f, listOf(selfId), label = wren)
        val rows = picture(emptyList(), emptyList(), calls).speciesRows(names, configuration, regional)
        assertEquals(FieldRegionalMark.UNCERTAIN, rows.first().regionalMark)
        val cards = screen(picture(emptyList(), emptyList(), calls), regional).birdCards
        assertEquals("House Wren", cards.first().commonName)
        assertEquals(FieldRegionalMark.UNCERTAIN, cards.first().regionalMark)
        assertEquals(cap + 1, cards.size, "the screen cuts the list and offers the rest")
        assertTrue(cards.isCutAt(cap))
    }

    @Test
    fun theNotificationShowsTheNewestBirdAndMarksAnUnusualOne() {
        assertEquals("House Wren 0.8 (unusual here)", robinThenWren.notificationSpecies(names, configuration, regional)?.title)
        assertEquals("House Wren 0.8", robinThenWren.notificationSpecies(names, configuration)?.title)
    }

    /** This phone has no range model; the mark came with the other phone's report. */
    @Test
    fun aPhoneWithoutTheModelShowsAnotherPhonesMark() {
        fun phoneWithoutModel(region: FieldSessionRegion?) = FieldRegionalLikelihoodEstimator(FieldRegionalLikelihoodConfiguration(), null, null, ::birdnetRowOfSessionLabelId).update(region, enabled = true)
        fun robinAndWren(wrenScore: Float) = picture(
            emptyList(), emptyList(),
            listOf(
                call(1u, 80 * SECOND_NS, 0.3f, listOf(selfId), label = robin),
                call(2u, 90 * SECOND_NS, wrenScore, listOf(selfId), label = wren).copy(regionallyUnlikely = true),
            ),
        )
        for (regionalHere in listOf(phoneWithoutModel(FieldSessionRegion(45.0, -93.3, 48u)), FieldRegionalPicture.INACTIVE, regional)) {
            assertEquals("American Robin", robinAndWren(0.6f).headlineCall(names, configuration, regionalHere)?.commonName, "${regionalHere.state}")
            assertEquals(FieldRegionalMark.UNCERTAIN, screen(robinAndWren(0.6f), regionalHere).birdCards.first().regionalMark, "${regionalHere.state}")
            assertEquals(FieldRegionalMark.UNUSUAL, robinAndWren(0.7f).headlineCall(names, configuration, regionalHere)?.regionalMark, "${regionalHere.state}")
        }
    }

    @Test
    fun oneSureCallKeepsASpeciesFromBeingUncertain() {
        fun wrenCard(vararg scores: Float) = screen(
            picture(emptyList(), emptyList(), scores.mapIndexed { index, score -> call((index + 1).toULong(), (80L + index) * SECOND_NS, score, listOf(selfId), label = wren) }), regional,
        ).birdCards.single()
        assertEquals(FieldRegionalMark.UNCERTAIN, wrenCard(0.3f, 0.69f).regionalMark)
        assertEquals(FieldRegionalMark.UNUSUAL, wrenCard(0.75f, 0.3f).regionalMark)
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
