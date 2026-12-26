package com.minimappr.field.android.classify

import android.os.Build
import android.os.Debug
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.minimappr.field.FieldClassifierConfiguration
import com.minimappr.field.classify.BirdnetV3OnnxClassifier
import com.minimappr.field.classify.FieldClassificationWindowKey
import com.minimappr.field.classify.FieldClassificationWorker
import com.minimappr.field.classify.FieldClassifierAvailability
import com.minimappr.field.classify.FieldSpeciesRowAdmission
import com.minimappr.field.classify.FieldWindowClassificationReport
import com.minimappr.field.classify.ScoredSpecies
import com.minimappr.field.models.AndroidFieldModelStoreFactory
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
 * Real BirdNET+ V3 on the phone: the American Robin fixture must come out
 * top. Needs the model pushed first (`field-app/scripts/push_birdnet_model.sh
 * <serial>`). Logs load time, per-window latency and memory under tag
 * [LOG_TAG] (the per-device latency measurement for the plan's A03s risk).
 */
@RunWith(AndroidJUnit4::class)
class BirdnetOnDeviceClassificationTest {
    // `-e intraOpThreads N` sweeps the ORT thread count without a rebuild.
    private val configuration = FieldClassifierConfiguration().let { defaults ->
        val threadOverride = InstrumentationRegistry.getArguments().getString(INTRA_OP_THREADS_ARGUMENT)?.toInt()
        defaults.copy(intraOpThreadCount = threadOverride ?: defaults.intraOpThreadCount)
    }
    private val targetContext = InstrumentationRegistry.getInstrumentation().targetContext
    private val storeScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private lateinit var classifier: BirdnetV3OnnxClassifier

    /** Through the K1 store, as runs resolve it: a pushed copy is its EXTERNALLY_PUSHED source. */
    @Before
    fun requirePushedModel() {
        val modelStore = AndroidFieldModelStoreFactory.createAndStart(targetContext, allowDownloadOverMeteredNetwork = { false }, scope = storeScope)
        classifier = BirdnetV3OnnxClassifier.fromModelStore(modelStore, configuration)
        val availability = classifier.currentAvailability()
        assertFalse(
            "model missing ($availability): run field-app/scripts/push_birdnet_model.sh <serial>",
            availability is FieldClassifierAvailability.ModelMissing,
        )
    }

    @After
    fun releaseModel() {
        classifier.release()
        storeScope.cancel()
    }

    private fun robinWindow(): FloatArray {
        val wavBytes = InstrumentationRegistry.getInstrumentation().context.assets.open(ROBIN_FIXTURE_ASSET).use { it.readBytes() }
        val fixture = readPcm16Wav(wavBytes)
        val resampled = resampleWindowedSinc(fixture.samples, fixture.sampleRateHz, configuration.inputSampleRateHz)
        val hop = configuration.inputSampleRateHz / LOUDEST_WINDOW_SEARCH_HOPS_PER_SECOND
        val start = loudestWindowStart(resampled, configuration.windowSampleCount, hop)
        val window = resampled.copyOfRange(start, start + configuration.windowSampleCount)
        Log.i(LOG_TAG, "fixture ${fixture.sampleRateHz} Hz ${fixture.samples.size} samples; window start ${start}/${resampled.size} rms ${"%.1f".format(rmsDbfs(window))} dBFS")
        return window
    }

    @Test
    fun americanRobinFixtureIsTheTopSpecies() {
        val window = robinWindow()
        val nativeHeapBeforeBytes = Debug.getNativeHeapAllocatedSize()
        val loadStarted = SystemClock.elapsedRealtimeNanos()
        val availability = classifier.ensureLoaded()
        val loadMilliseconds = (SystemClock.elapsedRealtimeNanos() - loadStarted) / NANOSECONDS_PER_MILLISECOND
        assertTrue("load: $availability", availability is FieldClassifierAvailability.Ready)
        val nativeHeapAfterLoadBytes = Debug.getNativeHeapAllocatedSize()

        val latenciesMilliseconds = mutableListOf<Double>()
        var ranked = emptyList<ScoredSpecies>()
        repeat(WARM_UP_RUN_COUNT + TIMED_RUN_COUNT) { run ->
            val started = SystemClock.elapsedRealtimeNanos()
            ranked = classifier.classifyWindow(window, configuration.rankedSpeciesCount, FieldSpeciesRowAdmission.ALL).admitted
            val elapsed = (SystemClock.elapsedRealtimeNanos() - started) / NANOSECONDS_PER_MILLISECOND
            if (run >= WARM_UP_RUN_COUNT) latenciesMilliseconds += elapsed else Log.i(LOG_TAG, "first inference ${"%.0f".format(elapsed)} ms")
        }
        val sorted = latenciesMilliseconds.sorted()
        Log.i(
            LOG_TAG,
            "device=${Build.MODEL} soc=${Build.SOC_MODEL} threads=${configuration.intraOpThreadCount} " +
                "load_ms=${"%.0f".format(loadMilliseconds)} " +
                "inference_ms median=${"%.0f".format(sorted[sorted.size / 2])} min=${"%.0f".format(sorted.first())} max=${"%.0f".format(sorted.last())} " +
                "native_heap_mb before=${nativeHeapBeforeBytes / BYTES_PER_MEGABYTE} after_load=${nativeHeapAfterLoadBytes / BYTES_PER_MEGABYTE} " +
                "after_runs=${Debug.getNativeHeapAllocatedSize() / BYTES_PER_MEGABYTE} pss_mb=${Debug.getPss() / KILOBYTES_PER_MEGABYTE}",
        )
        Log.i(LOG_TAG, "ranked: " + ranked.joinToString { "${it.commonName} (${it.labelId}) ${"%.3f".format(it.score)}" })

        val top = ranked.first()
        assertEquals("top species was ${top.commonName} ${top.score}", ROBIN_SCIENTIFIC_NAME, top.scientificName)
        assertEquals(ROBIN_COMMON_NAME, top.commonName)
        assertTrue("robin score ${top.score} below report threshold", top.score >= configuration.reportScoreThreshold)

        classifier.release()
        assertEquals(FieldClassifierAvailability.ModelPresentNotLoaded, classifier.currentAvailability())
    }

    @Test
    fun workerLoadsLazilyReportsTheRobinAndDropsWindowsWhileBusy() {
        val window = robinWindow()
        val reports = LinkedBlockingQueue<FieldWindowClassificationReport>()
        val worker = FieldClassificationWorker(classifier, configuration, onWindowClassified = { reports.put(it) })
        worker.start()
        try {
            val key = FieldClassificationWindowKey(firstDeviceSampleIndex = 0, deviceSampleCount = DEVICE_SAMPLES_PER_WINDOW)
            assertTrue(worker.offerWindow(key) { window })
            // Offered immediately while the first window loads + runs: must drop, not block.
            val offerStarted = SystemClock.elapsedRealtimeNanos()
            assertFalse(worker.offerWindow(key.copy(firstDeviceSampleIndex = DEVICE_SAMPLES_PER_WINDOW)) { window })
            val offerMilliseconds = (SystemClock.elapsedRealtimeNanos() - offerStarted) / NANOSECONDS_PER_MILLISECOND
            assertTrue("busy offer took $offerMilliseconds ms", offerMilliseconds < NON_BLOCKING_OFFER_BUDGET_MILLISECONDS)

            val report = checkNotNull(reports.poll(WORKER_REPORT_TIMEOUT_SECONDS, TimeUnit.SECONDS)) { "no worker report" }
            Log.i(LOG_TAG, "worker: inference ${"%.0f".format(report.inferenceMilliseconds)} ms, queue wait (incl. lazy load) ${"%.0f".format(report.queueWaitMilliseconds)} ms")
            assertEquals(ROBIN_COMMON_NAME, report.reportedSpecies.first().commonName)
            val status = worker.status.value
            assertEquals(1, status.droppedBusyWindowCount)
            assertEquals(1, status.classifiedWindowCount)
            assertTrue(status.availability is FieldClassifierAvailability.Ready)
        } finally {
            worker.stop()
        }
        assertEquals(FieldClassifierAvailability.ModelPresentNotLoaded, worker.status.value.availability)
    }

    private companion object {
        const val LOG_TAG = "FieldClassifierBench"
        const val INTRA_OP_THREADS_ARGUMENT = "intraOpThreads"
        const val ROBIN_FIXTURE_ASSET = "amro_song_xc132864.wav"
        const val ROBIN_COMMON_NAME = "American Robin"
        const val ROBIN_SCIENTIFIC_NAME = "Turdus migratorius"
        const val LOUDEST_WINDOW_SEARCH_HOPS_PER_SECOND = 4
        const val WARM_UP_RUN_COUNT = 1
        const val TIMED_RUN_COUNT = 5
        const val DEVICE_SAMPLES_PER_WINDOW = 144_000L
        const val NON_BLOCKING_OFFER_BUDGET_MILLISECONDS = 5.0
        const val WORKER_REPORT_TIMEOUT_SECONDS = 60L
        const val NANOSECONDS_PER_MILLISECOND = 1_000_000.0
        const val BYTES_PER_MEGABYTE = 1_048_576L
        const val KILOBYTES_PER_MEGABYTE = 1_024L
    }
}
