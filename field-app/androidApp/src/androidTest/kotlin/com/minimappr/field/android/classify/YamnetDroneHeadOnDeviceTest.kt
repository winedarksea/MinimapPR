package com.minimappr.field.android.classify

import android.os.Build
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.minimappr.field.FieldClassifierConfiguration
import com.minimappr.field.classify.AndroidFieldClassifierChainStageFactory
import com.minimappr.field.classify.FieldClassificationWindowKey
import com.minimappr.field.classify.FieldClassificationWorker
import com.minimappr.field.classify.FieldClassifierAvailability
import com.minimappr.field.classify.FieldClassifierChainConfiguration
import com.minimappr.field.classify.FieldClassifierChainPlan
import com.minimappr.field.classify.FieldClassifierChainPlanSource
import com.minimappr.field.classify.FieldClassifierModelIds
import com.minimappr.field.classify.FieldWindowClassificationReport
import com.minimappr.field.classify.YamnetOnnxClassifier
import com.minimappr.field.ffi.defaultFieldPhoneClassifierChainJson
import com.minimappr.field.ffi.setChainMemberEnabled
import com.minimappr.field.models.AndroidFieldModelStoreFactory
import com.minimappr.field.models.FieldModelMemberIds
import com.minimappr.field.models.FieldModelStore
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit

/**
 * Real YAMNet + drone head on the phone, from the APK's bundled assets via
 * the model store (no push needed): the American Crow fixture must be a
 * "Crow" to YAMNet and not a drone to the head (Rust frame vote). Logs
 * per-member load and inference times under [LOG_TAG] (the plan's
 * per-model timing on the A03s).
 */
@RunWith(AndroidJUnit4::class)
class YamnetDroneHeadOnDeviceTest {
    private val configuration = FieldClassifierConfiguration()
    private val chainConfiguration = FieldClassifierChainConfiguration()
    private val targetContext = InstrumentationRegistry.getInstrumentation().targetContext
    private val storeScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private lateinit var modelStore: FieldModelStore

    @Before
    fun openModelStore() {
        modelStore = AndroidFieldModelStoreFactory.createAndStart(targetContext, allowDownloadOverMeteredNetwork = { false }, scope = storeScope)
    }

    @After
    fun closeModelStore() = storeScope.cancel()

    /** Loudest 3 s of the crow clip at 16 kHz, conditioned as Rust conditions YAMNet windows. */
    private fun crowWindow(): FloatArray {
        val wavBytes = InstrumentationRegistry.getInstrumentation().context.assets.open(CROW_FIXTURE_ASSET).use { it.readBytes() }
        val fixture = readPcm16Wav(wavBytes)
        val resampled = resampleWindowedSinc(fixture.samples, fixture.sampleRateHz, chainConfiguration.yamnetInputSampleRateHz)
        val hop = chainConfiguration.yamnetInputSampleRateHz / LOUDEST_WINDOW_SEARCH_HOPS_PER_SECOND
        val start = loudestWindowStart(resampled, chainConfiguration.yamnetWindowSampleCount, hop)
        return conditionLikeTheYamnetServerProfile(resampled.copyOfRange(start, start + chainConfiguration.yamnetWindowSampleCount))
    }

    @Test
    fun bundledYamnetResolvesAndLoads() {
        val yamnet = YamnetOnnxClassifier.fromModelStore(modelStore, configuration, chainConfiguration)
        try {
            assertFalse("YAMNet asset not resolved: ${yamnet.currentAvailability()}", yamnet.currentAvailability() is FieldClassifierAvailability.ModelMissing)
            val availability = yamnet.ensureLoaded()
            assertTrue("load: $availability", availability is FieldClassifierAvailability.Ready)
            assertEquals(YAMNET_CLASS_COUNT, yamnet.classMap?.size)
            Log.i(LOG_TAG, "device=${Build.MODEL} yamnet load_ms=${(availability as FieldClassifierAvailability.Ready).modelLoadMilliseconds}")
        } finally {
            yamnet.release()
        }
    }

    @Test
    fun crowFixtureIsACrowToYamnetAndNotADroneToTheHead() {
        val window = crowWindow()
        val droneDetectionChain = setChainMemberEnabled(
            setChainMemberEnabled(defaultFieldPhoneClassifierChainJson(), FieldModelMemberIds.YAMNET, true),
            FieldModelMemberIds.DRONE_HEAD,
            true,
        )
        val plan = FieldClassifierChainPlan.fromChainJson(droneDetectionChain).let { full ->
            // BirdNET is a download, not bundled; this test covers the bundled members.
            FieldClassifierChainPlan(full.members.filter { it.memberId != FieldModelMemberIds.BIRDNET })
        }
        val reports = LinkedBlockingQueue<FieldWindowClassificationReport>()
        val worker = FieldClassificationWorker(
            FieldClassifierChainPlanSource.fixed(plan),
            AndroidFieldClassifierChainStageFactory(modelStore, configuration, chainConfiguration),
            configuration,
            chainConfiguration,
            onWindowClassified = { reports.put(it) },
        )
        worker.start()
        try {
            repeat(WARM_UP_RUN_COUNT + TIMED_RUN_COUNT) { run ->
                val key = FieldClassificationWindowKey(firstDeviceSampleIndex = run * DEVICE_SAMPLES_PER_WINDOW, deviceSampleCount = DEVICE_SAMPLES_PER_WINDOW)
                assertTrue(worker.offerWindow(key) { modelId ->
                    check(modelId == FieldClassifierModelIds.YAMNET) { "only YAMNet fetches PCM here, got $modelId" }
                    window
                })
                val yamnetReport = checkNotNull(reports.poll(WORKER_REPORT_TIMEOUT_SECONDS, TimeUnit.SECONDS)) { "no YAMNet report" }
                val droneReport = checkNotNull(reports.poll(WORKER_REPORT_TIMEOUT_SECONDS, TimeUnit.SECONDS)) { "no drone head report" }
                assertEquals(FieldModelMemberIds.YAMNET, yamnetReport.memberId)
                assertEquals(FieldModelMemberIds.DRONE_HEAD, droneReport.memberId)
                Log.i(LOG_TAG, "run $run yamnet ${yamnetReport.rankedSpecies.joinToString { "${it.commonName} ${"%.3f".format(it.score)}" }}")
                Log.i(LOG_TAG, "run $run drone_head ranked ${droneReport.rankedSpecies.joinToString { "${it.scientificName} ${"%.3f".format(it.score)}" }} reported ${droneReport.reportedSpecies.map { it.scientificName }}")
                assertTrue("YAMNet did not report Crow", yamnetReport.reportedSpecies.any { it.commonName == CROW_YAMNET_CLASS })
                assertFalse("crow called a drone", droneReport.reportedSpecies.any { it.scientificName == DRONE_LABEL })
                while (worker.status.value.windowInFlight) Thread.sleep(POLL_MILLISECONDS)
            }
            val members = worker.status.value.members
            members.forEach { member ->
                Log.i(
                    LOG_TAG,
                    "device=${Build.MODEL} soc=${Build.SOC_MODEL} member=${member.memberId} state=${member.availability} " +
                        "inference_ms last=${member.lastInferenceMilliseconds} mean=${member.meanInferenceMilliseconds} max=${member.maximumInferenceMilliseconds}",
                )
            }
            assertTrue(members.all { it.classifiedWindowCount == (WARM_UP_RUN_COUNT + TIMED_RUN_COUNT).toLong() })
        } finally {
            worker.stop()
        }
    }

    private companion object {
        const val LOG_TAG = "FieldClassifierBench"
        const val CROW_FIXTURE_ASSET = "amcr_caw_xc682428.wav"
        const val CROW_YAMNET_CLASS = "Crow"
        const val DRONE_LABEL = "drone"
        const val YAMNET_CLASS_COUNT = 521
        const val LOUDEST_WINDOW_SEARCH_HOPS_PER_SECOND = 4
        const val WARM_UP_RUN_COUNT = 1
        const val TIMED_RUN_COUNT = 3
        const val DEVICE_SAMPLES_PER_WINDOW = 144_000L
        const val WORKER_REPORT_TIMEOUT_SECONDS = 60L
        const val POLL_MILLISECONDS = 5L
    }
}
