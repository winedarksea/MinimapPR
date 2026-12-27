package com.minimappr.field.classify

import com.minimappr.field.FieldClassifierConfiguration
import com.minimappr.field.capture.DropWhileBusyBackpressureGate
import com.minimappr.field.json.JsonObjectBuilder
import com.minimappr.field.recording.FieldRunEventLog
import com.minimappr.field.recording.FieldRunEventTypes
import com.minimappr.field.testsupport.FakeFieldSpeciesClassifier
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking

class FieldClassificationWorkerTest {
    private val awaitSeconds = 5L
    private val configuration = FieldClassifierConfiguration(windowSampleCount = 16, rankedSpeciesCount = 3)
    private val robin = ScoredSpecies(11173, "American Robin", "Turdus migratorius", 0.81f)
    private val jay = ScoredSpecies(2048, "Blue Jay", "Cyanocitta cristata", 0.30f)
    private val crow = ScoredSpecies(900, "American Crow", "Corvus brachyrhynchos", 0.10f)
    private val events = RecordingEventLog()
    private val reports = LinkedBlockingQueue<FieldWindowClassificationReport>()
    private var worker: FieldClassificationWorker? = null

    private class RecordingEventLog : FieldRunEventLog {
        val lines: MutableList<Pair<String, String>> = Collections.synchronizedList(mutableListOf())
        override fun append(type: String, fields: JsonObjectBuilder.() -> Unit) {
            lines += type to JsonObjectBuilder().apply(fields).build()
        }
        fun ofType(type: String) = synchronized(lines) { lines.filter { it.first == type }.map { it.second } }
    }

    private fun startWorker(classifier: FakeFieldSpeciesClassifier) =
        FieldClassificationWorker(classifier, configuration, events, onWindowClassified = { reports.put(it) }).also {
            worker = it
            it.start()
        }

    private fun windowKey(index: Long) = FieldClassificationWindowKey(index, deviceSampleCount = 144_000)

    @AfterTest
    fun stopWorker() = worker?.stop() ?: Unit

    @Test
    fun classifiesOffThreadAndReportsOnlySpeciesAtOrAboveTheThreshold() {
        val classifier = FakeFieldSpeciesClassifier(windowSampleCount = 16, scoreWindow = { listOf(crow, robin, jay) })
        val worker = startWorker(classifier)
        assertTrue(worker.offerWindow(windowKey(48_000)) { FloatArray(16) })
        val report = assertNotNull(reports.poll(awaitSeconds, TimeUnit.SECONDS))
        assertEquals(listOf(robin, jay, crow), report.rankedSpecies)
        assertEquals(listOf(robin, jay), report.reportedSpecies, "threshold 0.25 keeps robin and jay")
        assertEquals(48_000, report.windowKey.firstDeviceSampleIndex)
        assertIs<FieldClassifierAvailability.Ready>(worker.status.value.availability)
        // The report comes before the window is counted and logged.
        assertTrue(awaitCondition { !worker.status.value.windowInFlight })
        assertEquals(1, worker.status.value.classifiedWindowCount)
        val windowLine = events.ofType(FieldRunEventTypes.CLASSIFICATION_WINDOW).single()
        assertTrue(windowLine.contains("\"outcome\":\"classified\""), windowLine)
        assertTrue(windowLine.contains("\"top_label_id\":11173"), windowLine)
        assertTrue(windowLine.contains("\"inference_ms\":"), windowLine)
    }

    @Test
    fun windowsOfferedWhileBusyAreDroppedWithoutBlockingOrFetchingPcm() {
        val inFlight = CountDownLatch(1)
        val releaseInference = CountDownLatch(1)
        val classifier = FakeFieldSpeciesClassifier(
            windowSampleCount = 16,
            beforeClassify = {
                inFlight.countDown()
                releaseInference.await(awaitSeconds, TimeUnit.SECONDS)
            },
            scoreWindow = { listOf(robin) },
        )
        val worker = startWorker(classifier)
        assertTrue(worker.offerWindow(windowKey(0)) { FloatArray(16) })
        assertTrue(inFlight.await(awaitSeconds, TimeUnit.SECONDS))
        var droppedProviderCalls = 0
        repeat(3) { index ->
            assertFalse(worker.offerWindow(windowKey(48_000L * (index + 1))) { droppedProviderCalls += 1; FloatArray(16) })
        }
        assertEquals(0, droppedProviderCalls, "a dropped window must not copy PCM")
        assertEquals(3, worker.status.value.droppedBusyWindowCount)
        assertEquals(3, events.ofType(FieldRunEventTypes.CLASSIFICATION_DROP).size)
        releaseInference.countDown()
        assertNotNull(reports.poll(awaitSeconds, TimeUnit.SECONDS))
        // The gate is free again once the window completes.
        assertTrue(awaitCondition { !worker.status.value.windowInFlight })
        assertTrue(worker.offerWindow(windowKey(192_000)) { FloatArray(16) })
        assertNotNull(reports.poll(awaitSeconds, TimeUnit.SECONDS))
        assertEquals(2, worker.status.value.acceptedWindowCount)
    }

    /** Whoever sees "not in flight" may offer at once; here that is the status change itself. */
    @Test
    fun aWindowOfferedAsSoonAsTheStatusIsIdleIsAccepted() = runBlocking {
        val worker = startWorker(FakeFieldSpeciesClassifier(windowSampleCount = 16, scoreWindow = { listOf(robin) }))
        val acceptedOnIdle = LinkedBlockingQueue<Boolean>()
        // Unconfined: runs inside the worker's own status update.
        val watching = launch(Dispatchers.Unconfined) {
            worker.status.first { it.acceptedWindowCount == 1L && !it.windowInFlight }
            acceptedOnIdle.put(worker.offerWindow(windowKey(48_000)) { FloatArray(16) })
        }
        assertTrue(worker.offerWindow(windowKey(0)) { FloatArray(16) })
        assertEquals(true, acceptedOnIdle.poll(awaitSeconds, TimeUnit.SECONDS), "accepted although the first window has only just ended")
        watching.join()
    }

    /** The next window arrives between the end of one and its status. */
    @Test
    fun theEndOfAWindowNeverHidesTheNextOne() {
        val secondInFlight = CountDownLatch(1)
        val finishSecond = CountDownLatch(1)
        lateinit var worker: FieldClassificationWorker
        val gate = object : DropWhileBusyBackpressureGate() {
            override fun release() {
                super.release()
                if (acceptedWindowCount == 1L) assertTrue(worker.offerWindow(windowKey(48_000)) { FloatArray(16) })
            }
        }
        var windows = 0
        val classifier = FakeFieldSpeciesClassifier(windowSampleCount = 16, beforeClassify = {
            windows += 1
            if (windows == 2) {
                secondInFlight.countDown()
                finishSecond.await(awaitSeconds, TimeUnit.SECONDS)
            }
        }, scoreWindow = { listOf(robin) })
        worker = FieldClassificationWorker(
            FieldClassifierChainPlanSource.fixed(FieldClassifierChainPlan.birdnetOnly(configuration.reportScoreThreshold.toDouble())),
            { FieldClassifierChainStage.Species(classifier) }, configuration, eventLog = events, backpressureGate = gate,
        ).also { this.worker = it }
        worker.start()
        assertTrue(worker.offerWindow(windowKey(0)) { FloatArray(16) })
        assertTrue(secondInFlight.await(awaitSeconds, TimeUnit.SECONDS))
        assertTrue(worker.status.value.windowInFlight, "the second window is being classified")
        finishSecond.countDown()
        assertTrue(awaitCondition { !worker.status.value.windowInFlight })
    }

    @Test
    fun missingModelSkipsWindowsThenPicksUpAModelPushedMidRun() {
        val classifier = FakeFieldSpeciesClassifier(windowSampleCount = 16, modelPresent = false, scoreWindow = { listOf(robin) })
        val worker = startWorker(classifier)
        assertIs<FieldClassifierAvailability.ModelMissing>(worker.status.value.availability)
        assertTrue(worker.offerWindow(windowKey(0)) { FloatArray(16) })
        assertTrue(awaitCondition { worker.status.value.skippedUnavailableWindowCount == 1L && !worker.status.value.windowInFlight })
        assertTrue(events.ofType(FieldRunEventTypes.CLASSIFICATION_WINDOW).single().contains("skipped_model_missing"))
        assertTrue(events.ofType(FieldRunEventTypes.CLASSIFIER_STATE).first().contains("\"state\":\"model_missing\""))

        classifier.modelPresent = true
        assertTrue(worker.offerWindow(windowKey(48_000)) { FloatArray(16) })
        assertNotNull(reports.poll(awaitSeconds, TimeUnit.SECONDS))
        assertIs<FieldClassifierAvailability.Ready>(worker.status.value.availability)
    }

    @Test
    fun failedLoadIsStickyAndNotRetriedPerWindow() {
        val classifier = FakeFieldSpeciesClassifier(windowSampleCount = 16, loadFailureReason = "truncated model")
        val worker = startWorker(classifier)
        repeat(2) { index ->
            assertTrue(awaitCondition { !worker.status.value.windowInFlight })
            assertTrue(worker.offerWindow(windowKey(48_000L * index)) { FloatArray(16) })
        }
        assertTrue(awaitCondition { worker.status.value.skippedUnavailableWindowCount == 2L })
        assertEquals(FieldClassifierAvailability.LoadFailed("truncated model"), worker.status.value.availability)
        assertEquals(1, classifier.ensureLoadedCallCount, "the second window must not retry the load")
    }

    @Test
    fun failedLoadIsReportedOnceSoTheHostReDealsTheModelsDuty() {
        val classifier = FakeFieldSpeciesClassifier(windowSampleCount = 16, loadFailureReason = "truncated model")
        val loadFailures = Collections.synchronizedList(mutableListOf<UShort>())
        val worker = FieldClassificationWorker(
            FieldClassifierChainPlanSource.fixed(FieldClassifierChainPlan.birdnetOnly(configuration.reportScoreThreshold.toDouble())),
            { FieldClassifierChainStage.Species(classifier) },
            configuration,
            eventLog = events,
            onClassifierModelLoadFailed = { loadFailures += it },
        ).also {
            worker = it
            it.start()
        }
        repeat(2) { index ->
            assertTrue(awaitCondition { !worker.status.value.windowInFlight })
            assertTrue(worker.offerWindow(windowKey(48_000L * index)) { FloatArray(16) })
        }
        assertTrue(awaitCondition { worker.status.value.skippedUnavailableWindowCount == 2L })
        assertEquals(listOf(FieldClassifierModelIds.BIRDNET), loadFailures.toList(), "reported once, not per window")
    }

    @Test
    fun inferenceFailureIsCountedAndTheWorkerKeepsGoing() {
        val classifier = FakeFieldSpeciesClassifier(windowSampleCount = 16, scoreWindow = { listOf(robin) })
        val worker = startWorker(classifier)
        assertTrue(worker.offerWindow(windowKey(0)) { FloatArray(5) })
        assertTrue(awaitCondition { worker.status.value.failedWindowCount == 1L && !worker.status.value.windowInFlight })
        assertTrue(worker.offerWindow(windowKey(48_000)) { FloatArray(16) })
        assertNotNull(reports.poll(awaitSeconds, TimeUnit.SECONDS))
    }

    @Test
    fun stopReleasesTheModelOnTheWorkerThreadAndRefusesNewWindows() {
        val classifier = FakeFieldSpeciesClassifier(windowSampleCount = 16, scoreWindow = { listOf(robin) })
        val worker = startWorker(classifier)
        assertTrue(worker.offerWindow(windowKey(0)) { FloatArray(16) })
        assertNotNull(reports.poll(awaitSeconds, TimeUnit.SECONDS))
        worker.stop()
        assertEquals(1, classifier.releaseCount)
        assertFalse(classifier.loaded)
        assertFalse(worker.offerWindow(windowKey(48_000)) { FloatArray(16) })
        assertEquals(0, worker.status.value.droppedBusyWindowCount, "a stopped worker's refusals are not busy drops")
    }

    @Test
    fun aThrowingReportCallbackIsCountedAndTheWorkerKeepsGoing() {
        val classifier = FakeFieldSpeciesClassifier(windowSampleCount = 16, scoreWindow = { listOf(robin) })
        var callbackCalls = 0
        val worker = FieldClassificationWorker(classifier, configuration, events, onWindowClassified = { report ->
            callbackCalls += 1
            // First window: the FFI refuses (e.g. a destroyed object racing close).
            if (callbackCalls == 1) throw IllegalStateException("FieldMeshDevice object has already been destroyed")
            reports.put(report)
        }).also {
            this.worker = it
            it.start()
        }
        assertTrue(worker.offerWindow(windowKey(0)) { FloatArray(16) })
        assertTrue(awaitCondition { worker.status.value.reportFailedWindowCount == 1L && !worker.status.value.windowInFlight })
        assertTrue(events.ofType(FieldRunEventTypes.CLASSIFICATION_WINDOW).any { it.contains("\"outcome\":\"report_failed\"") })
        assertTrue(worker.offerWindow(windowKey(48_000)) { FloatArray(16) }, "the gate was released")
        assertNotNull(reports.poll(awaitSeconds, TimeUnit.SECONDS), "the worker thread survived")
        worker.stop()
        assertEquals(1, classifier.releaseCount, "the model is still released on stop")
    }

    @Test
    fun pcmIsFetchedOnTheWorkerThreadAndAFailedFetchIsCounted() {
        val classifier = FakeFieldSpeciesClassifier(windowSampleCount = 16, scoreWindow = { listOf(robin) })
        val worker = startWorker(classifier)
        val providerThreads = LinkedBlockingQueue<Thread>()
        assertTrue(worker.offerWindow(windowKey(0)) { throw IllegalArgumentException("window 0+144000 not buffered") })
        assertTrue(awaitCondition { worker.status.value.pcmUnavailableWindowCount == 1L && !worker.status.value.windowInFlight })
        assertTrue(events.ofType(FieldRunEventTypes.CLASSIFICATION_WINDOW).single().contains("\"outcome\":\"pcm_unavailable\""))
        assertTrue(worker.offerWindow(windowKey(48_000)) { providerThreads.put(Thread.currentThread()); FloatArray(16) })
        assertNotNull(reports.poll(awaitSeconds, TimeUnit.SECONDS))
        val providerThread = assertNotNull(providerThreads.poll(awaitSeconds, TimeUnit.SECONDS))
        assertTrue(providerThread !== Thread.currentThread(), "the PCM provider must not run on the offering (capture) thread")
    }

    @Test
    fun aClassifierThatThrowsAnUncheckedErrorStillReleasesTheModelOnStop() {
        val classifier = FakeFieldSpeciesClassifier(windowSampleCount = 16, beforeClassify = { throw IllegalStateException("ORT session closed") })
        val worker = startWorker(classifier)
        assertTrue(worker.offerWindow(windowKey(0)) { FloatArray(16) })
        assertTrue(awaitCondition { worker.status.value.failedWindowCount == 1L && !worker.status.value.windowInFlight })
        worker.stop()
        assertEquals(1, classifier.releaseCount)
    }

    private fun awaitCondition(condition: () -> Boolean): Boolean {
        val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(awaitSeconds)
        while (System.nanoTime() < deadline) {
            if (condition()) return true
            Thread.sleep(POLL_MILLISECONDS)
        }
        return condition()
    }

    private companion object {
        const val POLL_MILLISECONDS = 5L
    }
}
