package com.minimappr.field.session

import com.minimappr.field.FieldClassifierConfiguration
import com.minimappr.field.FieldSessionConfiguration
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.classify.ScoredSpecies
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.session.SessionLaunchParameters
import com.minimappr.field.settings.DEFAULT_REPORTABLE_SOUND_CATEGORIES
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking

/** A classifying phone declares its model (BirdNET), as the app does; no runnable model means off duty. */
private val DECLARED_BIRDNET_MODEL_IDS = listOf<UShort>(3u)

/**
 * "Listen solo": a one-phone host with no transport and no speaker (the
 * Android CAPTURE run), capture → Stage-1 → classifier → detection in its
 * own session picture, with no partner. Real time, ~5–15 s.
 */
class SoloListeningSessionTest {
    private val captureStepMilliseconds = 10L
    private val secondNs = 1_000_000_000L
    private val callStartS = 3L
    private val detectionTimeoutMilliseconds = 20_000L
    private val sparrow = ScoredSpecies(labelId = 9_000, commonName = "Song Sparrow", scientificName = "Melospiza melodia", score = 0.7f)

    @Test
    fun soloHostClassifiesACallIntoItsOwnPictureWithoutAPartner() = runBlocking {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val testStartNs = System.nanoTime()
        val trueNowNs = { System.nanoTime() - testStartNs }
        val phone = SyntheticPhone(monotonicOffsetNs = 5_000 * secondNs, captureStartTrueNs = 0)
        val tuning = SessionLaunchParameters(role = SessionLaunchRole.SOLO_CAPTURE, airTemperatureC = 20.0, runId = "solo-test").meshTuning()
        val world = SyntheticAcousticPairWorld(listOf(phone), distanceM = 0.0, selfPathM = 0.0, soundSpeedMps = tuning.speedOfSound(), trueNowNs = trueNowNs)
        val identity = FieldSessionIdentity.newHost()
        lateinit var controller: FieldSessionController
        val classifier = truthGradedFakeClassifier(sparrow)
        val bridge = FieldSessionClassifierBridge(classifier, FieldClassifierConfiguration()) { window, species ->
            controller.reportClassification(window, species)
        }
        controller = FieldSessionController(
            identity.deviceSetup("synthetic", "test", rollingBufferSeconds = 20, reportableSoundCategories = DEFAULT_REPORTABLE_SOUND_CATEGORIES, canEmitChirps = false, canClassify = true).copy(availableClassifierModelIds = DECLARED_BIRDNET_MODEL_IDS),
            tuning, FieldSessionConfiguration(), transport = null, playback = null, monotonicNanoTime = { phone.localNs(trueNowNs()) },
            classificationSink = bridge,
        )
        phone.controller = controller
        bridge.start()
        controller.start(scope)
        world.birdCalls += SyntheticBirdCall(callStartS * secondNs, eastM = 5.0, northM = 3.0)
        scope.launch {
            while (isActive) {
                world.captureUpToNow()
                delay(captureStepMilliseconds)
            }
        }
        try {
            var picture: FieldSessionPicture? = null
            val deadline = System.currentTimeMillis() + detectionTimeoutMilliseconds
            while (System.currentTimeMillis() < deadline) {
                picture = controller.sessionPictureNow()
                if (picture?.recentDetections?.isNotEmpty() == true) break
                delay(captureStepMilliseconds * 20)
            }
            val diagnostics = "picture: $picture\nclassifier: ${bridge.status.value}\nseam: ${controller.status.value.classification}"
            val detection = assertNotNull(picture?.recentDetections?.lastOrNull(), "no solo detection: $diagnostics")
            assertEquals(sparrow.labelId.toUInt(), detection.labelId, diagnostics)
            assertEquals(identity.nodeId, detection.nodeId, diagnostics)
            assertNotNull(detection.sessionTimeNs, "solo detection session time: $diagnostics")
            assertTrue(picture!!.coupleBearings.isEmpty(), "no partner, no bearing: $diagnostics")
            // The species list is built from calls, so a solo detection must still land in one.
            val call = assertNotNull(picture.calls.firstOrNull { it.callId == detection.callId }, "solo detection not in a call: $diagnostics")
            assertEquals(listOf(identity.nodeId), call.heardByNodeIds, diagnostics)
            assertTrue(classifier.classifiedWindowCount >= 1, diagnostics)
            val json = picture.toSessionPictureJson(bridge.status.value, FieldSpeciesNameLookup.NONE)
            assertTrue(json.startsWith("{\"self_node_id\":${identity.nodeId},\"session_time_ns\":") && json.contains("\"label_id\":${sparrow.labelId}"), json)
        } finally {
            bridge.stop()
            controller.close()
            scope.cancel()
        }
    }
}
