package com.minimappr.field.session

import com.minimappr.field.classify.FieldRegionalMark
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.classify.ScoredSpecies
import com.minimappr.field.ui.live.LiveHeadlineCall
import com.minimappr.field.ui.live.LiveTestPictures
import com.minimappr.field.ui.live.headlineCall
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import kotlinx.coroutines.runBlocking

/**
 * "Listen solo": capture → Stage-1 → classifier → detection in the phone's
 * own session picture, with no partner. Real time, ~5–15 s each.
 */
class SoloListeningSessionTest {
    private val callStartNs = 3L * SoloSyntheticSession.SECOND_NS
    private val sparrow = ScoredSpecies(labelId = 9_000, commonName = "Song Sparrow", scientificName = "Melospiza melodia", score = 0.7f)

    private fun call(amplitude: Double = SyntheticBirdCall.DEFAULT_AMPLITUDE) = SyntheticBirdCall(callStartNs, eastM = 5.0, northM = 3.0, amplitude)

    @Test
    fun soloHostClassifiesACallIntoItsOwnPictureWithoutAPartner() = runBlocking {
        val classifier = truthGradedFakeClassifier(sparrow)
        SoloSyntheticSession(classifier).use { solo ->
            solo.world.birdCalls += call()
            val picture = solo.pictureWithADetection()
            val diagnostics = "picture: $picture\nclassifier: ${solo.bridge.status.value}\nseam: ${solo.controller.status.value.classification}"
            val detection = assertNotNull(picture?.recentDetections?.lastOrNull(), "no solo detection: $diagnostics")
            assertEquals(sparrow.labelId.toUInt(), detection.labelId, diagnostics)
            assertEquals(solo.identity.nodeId, detection.nodeId, diagnostics)
            assertNotNull(detection.sessionTimeNs, "solo detection session time: $diagnostics")
            assertTrue(picture!!.coupleBearings.isEmpty(), "no partner, no bearing: $diagnostics")
            // The species list is built from calls, so a solo detection must still land in one.
            val call = assertNotNull(picture.calls.firstOrNull { it.callId == detection.callId }, "solo detection not in a call: $diagnostics")
            assertEquals(listOf(solo.identity.nodeId), call.heardByNodeIds, diagnostics)
            assertTrue(classifier.classifiedWindowCount >= 1, diagnostics)
            val json = picture.toSessionPictureJson(solo.bridge.status.value, FieldSpeciesNameLookup.NONE)
            assertTrue(json.startsWith("{\"self_node_id\":${solo.identity.nodeId},\"session_time_ns\":") && json.contains("\"label_id\":${sparrow.labelId}"), json)
        }
    }

    /** One clip at [amplitude] of a species rare here, scored [score], through the real device to the headline; with its measured contrast. */
    private fun rareWrenHeard(amplitude: Double, score: Float): Pair<LiveHeadlineCall, Float> = runBlocking {
        val regional = LiveTestPictures.regionWhereWrensAreRare
        val wren = ScoredSpecies(LiveTestPictures.wrenId.toInt(), "House Wren", "Troglodytes aedon", score)
        SoloSyntheticSession(truthGradedFakeClassifier(wren), regional).use { solo ->
            solo.world.birdCalls += call(amplitude)
            val picture = assertNotNull(solo.pictureWithADetection())
            val headline = assertNotNull(picture.headlineCall(LiveTestPictures.names, LiveTestPictures.liveViewConfiguration, regional), "no call: $picture")
            headline to picture.recentDetections.first().stage1ContrastDb
        }
    }

    @Test
    fun theSameClipQuieterIsNotUncertainAndALoudOneWithALowScoreIs() {
        val (quiet, quietContrastDb) = rareWrenHeard(SyntheticBirdCall.DEFAULT_AMPLITUDE / 4, score = 0.9f)
        val (loud, loudContrastDb) = rareWrenHeard(SyntheticBirdCall.DEFAULT_AMPLITUDE * 4, score = 0.4f)
        assertTrue(quietContrastDb < loudContrastDb, "quiet $quietContrastDb dB, loud $loudContrastDb dB")
        assertEquals(FieldRegionalMark.UNUSUAL to FieldRegionalMark.UNCERTAIN, quiet.regionalMark to loud.regionalMark)
        assertEquals(0.9f to 0.4f, quiet.score to loud.score)
    }
}
