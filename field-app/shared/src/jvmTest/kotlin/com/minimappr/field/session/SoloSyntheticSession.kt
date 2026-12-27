package com.minimappr.field.session

import com.minimappr.field.FieldClassifierConfiguration
import com.minimappr.field.FieldSessionConfiguration
import com.minimappr.field.classify.FieldClassifierChainPlan
import com.minimappr.field.classify.FieldClassifierChainPlanSource
import com.minimappr.field.classify.FieldClassifierChainStage
import com.minimappr.field.classify.FieldRegionalPicture
import com.minimappr.field.classify.FieldSpeciesClassifier
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.settings.DEFAULT_REPORTABLE_SOUND_CATEGORIES
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

/** A classifying phone declares its model (BirdNET), as the app does; no runnable model means off duty. */
private val DECLARED_BIRDNET_MODEL_IDS = listOf<UShort>(3u)

/**
 * A one-phone host with no transport and no speaker (the Android CAPTURE
 * run) on synthetic sound, wired as the Android runner wires it. Real time.
 */
internal class SoloSyntheticSession(classifier: FieldSpeciesClassifier, regional: FieldRegionalPicture = FieldRegionalPicture.INACTIVE) : AutoCloseable {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val testStartNs = System.nanoTime()
    private val trueNowNs = { System.nanoTime() - testStartNs }
    private val phone = SyntheticPhone(monotonicOffsetNs = 5_000 * SECOND_NS, captureStartTrueNs = 0)
    private val tuning = SessionLaunchParameters(role = SessionLaunchRole.SOLO_CAPTURE, airTemperatureC = 20.0, runId = "solo-test").meshTuning()
    private val classifierConfiguration = FieldClassifierConfiguration()
    val identity = FieldSessionIdentity.newHost()
    val world = SyntheticAcousticPairWorld(listOf(phone), distanceM = 0.0, selfPathM = 0.0, soundSpeedMps = tuning.speedOfSound(), trueNowNs = trueNowNs)
    val bridge = FieldSessionClassifierBridge(
        FieldClassifierChainPlanSource.fixed(FieldClassifierChainPlan.birdnetOnly(classifierConfiguration.reportScoreThreshold.toDouble())),
        { FieldClassifierChainStage.Species(classifier) }, classifierConfiguration, birdnetRowAdmission = regional::birdnetRowAdmission,
    ) { window, species -> controller.reportClassification(window, species) }
    val controller: FieldSessionController = FieldSessionController(
        identity.deviceSetup("synthetic", "test", rollingBufferSeconds = 20, reportableSoundCategories = DEFAULT_REPORTABLE_SOUND_CATEGORIES, canEmitChirps = false, canClassify = true)
            .copy(availableClassifierModelIds = DECLARED_BIRDNET_MODEL_IDS),
        tuning, FieldSessionConfiguration(), transport = null, playback = null, monotonicNanoTime = { phone.localNs(trueNowNs()) },
        classificationSink = bridge,
    )

    init {
        phone.controller = controller
        controller.applyRegionallyUnlikelySpecies(regional)
        bridge.start()
        controller.start(scope)
        scope.launch {
            while (isActive) {
                world.captureUpToNow()
                delay(CAPTURE_STEP_MILLISECONDS)
            }
        }
    }

    /** The picture once it holds a detection, or the last one at the timeout. */
    suspend fun pictureWithADetection(): FieldSessionPicture? {
        var picture: FieldSessionPicture? = null
        val deadline = System.currentTimeMillis() + DETECTION_TIMEOUT_MILLISECONDS
        while (System.currentTimeMillis() < deadline) {
            picture = controller.sessionPictureNow()
            if (picture?.recentDetections?.isNotEmpty() == true) break
            delay(CAPTURE_STEP_MILLISECONDS * 20)
        }
        return picture
    }

    override fun close() {
        bridge.stop()
        controller.close()
        scope.cancel()
    }

    companion object {
        const val SECOND_NS = 1_000_000_000L
        private const val CAPTURE_STEP_MILLISECONDS = 10L
        private const val DETECTION_TIMEOUT_MILLISECONDS = 20_000L
    }
}
