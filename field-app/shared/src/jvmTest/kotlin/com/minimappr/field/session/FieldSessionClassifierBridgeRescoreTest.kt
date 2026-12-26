package com.minimappr.field.session

import com.minimappr.field.FieldClassifierConfiguration
import com.minimappr.field.classify.FieldClassifierChainPlan
import com.minimappr.field.classify.FieldClassifierChainPlanSource
import com.minimappr.field.classify.FieldClassifierChainStage
import com.minimappr.field.classify.FieldClassifierModelIds
import com.minimappr.field.classify.FieldSpeciesRowAdmission
import com.minimappr.field.classify.ScoredSpecies
import com.minimappr.field.ffi.FieldClassificationWindow
import com.minimappr.field.ffi.FieldRescoreFailure
import com.minimappr.field.testsupport.FakeFieldSpeciesClassifier
import java.util.concurrent.CountDownLatch
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

/**
 * Per-source rescoring (package 10) through the bridge and worker with a
 * stub model that hears species A in the window's first half and B in its
 * second: the window as heard names A (louder), and masking the other
 * source's half names each source on its own.
 */
class FieldSessionClassifierBridgeRescoreTest {
    private val awaitSeconds = 5L
    private val windowSampleCount = 64
    private val half = windowSampleCount / 2
    private val speciesA = ScoredSpecies(11173, "American Robin", "Turdus migratorius", 0.9f)
    private val speciesB = ScoredSpecies(9011, "Scarlet Tanager", "Piranga olivacea", 0.6f)

    private fun energy(samples: FloatArray, range: IntRange) = range.sumOf { (samples[it] * samples[it]).toDouble() } / range.count()

    /** A scores when the first half sounds, B when the second does. */
    private fun mixtureScores(samples: FloatArray): List<ScoredSpecies> = buildList {
        if (energy(samples, 0 until half) > AUDIBLE_ENERGY) add(speciesA)
        if (energy(samples, half until windowSampleCount) > AUDIBLE_ENERGY) add(speciesB)
    }

    private val mixture = FloatArray(windowSampleCount) { index -> if (index < half) 0.5f else 0.3f }

    /** The mixture with one half noise-filled near the floor, as the FFI's masked copy. */
    private fun masked(range: IntRange) = mixture.copyOf().also { samples -> for (index in range) samples[index] = NOISE_FLOOR_SAMPLE }

    private fun bridge(admission: FieldSpeciesRowAdmission = FieldSpeciesRowAdmission.ALL, beforeClassify: () -> Unit = {}): FieldSessionClassifierBridge {
        val classifier = FakeFieldSpeciesClassifier(windowSampleCount = windowSampleCount, beforeClassify = beforeClassify, scoreWindow = ::mixtureScores)
        val configuration = FieldClassifierConfiguration(windowSampleCount = windowSampleCount)
        return FieldSessionClassifierBridge(
            FieldClassifierChainPlanSource.fixed(FieldClassifierChainPlan.birdnetOnly(configuration.reportScoreThreshold.toDouble())),
            { FieldClassifierChainStage.Species(classifier) },
            configuration,
            birdnetRowAdmission = { admission },
        ) { _, _ -> }
    }

    private fun request(requestId: UInt, maskedRange: IntRange?) = FieldSourceRescoreRequest(requestId, FieldClassifierModelIds.BIRDNET) {
        FieldRescorePcm(mixture, maskedRange?.let(::masked), maskedRange?.let { it.count().toFloat() / windowSampleCount } ?: 0f)
    }

    @Test
    fun aTwoSpeciesMixtureNamesEachSourceWhenTheOtherIsMasked() {
        val bridge = bridge()
        val results = LinkedBlockingQueue<Pair<UInt, FieldSourceRescoreResult>>()
        bridge.start()
        try {
            // Source A's phone masks B's onset span, and B's phone masks A's.
            bridge.offerRescore(request(1u, half until windowSampleCount)) { results.put(1u to it) }
            bridge.offerRescore(request(2u, 0 until half)) { results.put(2u to it) }
            val byRequest = List(2) { assertNotNull(results.poll(awaitSeconds, TimeUnit.SECONDS)) }.toMap()
            val sourceA = assertIs<FieldSourceRescoreResult.Scored>(byRequest[1u])
            val sourceB = assertIs<FieldSourceRescoreResult.Scored>(byRequest[2u])
            assertEquals(listOf(speciesA, speciesB), sourceA.unmasked, "as heard, the louder A ranks first for both")
            assertEquals(listOf(speciesA, speciesB), sourceB.unmasked)
            assertEquals(listOf(speciesA), sourceA.masked, "B masked: A alone")
            assertEquals(listOf(speciesB), sourceB.masked, "A masked: B alone, never A")
            assertEquals(0.5f, sourceB.maskedFraction)
        } finally {
            bridge.stop()
        }
    }

    @Test
    fun aSpeciesUncertainHereTakesNoPartInNamingASource() {
        val bridge = bridge(admission = { row, _ -> row != speciesB.labelId })
        val results = LinkedBlockingQueue<FieldSourceRescoreResult>()
        bridge.start()
        try {
            bridge.offerRescore(request(1u, 0 until half), results::put)
            val scored = assertIs<FieldSourceRescoreResult.Scored>(assertNotNull(results.poll(awaitSeconds, TimeUnit.SECONDS)))
            assertEquals(listOf(speciesA) to emptyList(), scored.unmasked to scored.masked)
        } finally {
            bridge.stop()
        }
    }

    @Test
    fun rescoresWaitBehindAWindowInFlightAndAFullQueueAnswersBusy() {
        val classifying = CountDownLatch(1)
        val release = CountDownLatch(1)
        var firstCall = true
        val bridge = bridge(beforeClassify = {
            if (firstCall) {
                firstCall = false
                classifying.countDown()
                release.await(awaitSeconds, TimeUnit.SECONDS)
            }
        })
        val results = LinkedBlockingQueue<Pair<UInt, FieldSourceRescoreResult>>()
        val window = FieldClassificationWindow(48_000u, 144_000u, 12f, 2_000f, 6_000f, null, emptyList())
        bridge.start()
        try {
            bridge.offerClassificationWindow(window) { mixture }
            assertTrue(classifying.await(awaitSeconds, TimeUnit.SECONDS), "the window is in flight")
            val capacity = FieldClassifierConfiguration().rescoreQueueCapacity
            for (requestId in 1..capacity) bridge.offerRescore(request(requestId.toUInt(), null)) { results.put(requestId.toUInt() to it) }
            bridge.offerRescore(request(99u, null)) { results.put(99u to it) }
            val refused = assertNotNull(results.poll(awaitSeconds, TimeUnit.SECONDS))
            assertEquals(99u to FieldSourceRescoreResult.Failed(FieldRescoreFailure.BUSY), refused, "past the queue: Busy at once")
            release.countDown()
            val answered = List(capacity) { assertNotNull(results.poll(awaitSeconds, TimeUnit.SECONDS)) }
            assertEquals((1..capacity).map { it.toUInt() }.toSet(), answered.map { it.first }.toSet())
            assertTrue(answered.all { it.second is FieldSourceRescoreResult.Scored }, "queued rescores are not dropped: $answered")
        } finally {
            release.countDown()
            bridge.stop()
        }
    }

    @Test
    fun everyRescoreIsAnsweredOnceAcrossStopAndAModelThatNamesNoSpecies() {
        val bridge = bridge()
        val results = LinkedBlockingQueue<Pair<UInt, FieldSourceRescoreResult>>()
        bridge.start()
        val notSpecies = FieldSourceRescoreRequest(5u, FieldClassifierModelIds.YAMNET) { error("never fetched") }
        bridge.offerRescore(notSpecies) { results.put(5u to it) }
        assertEquals(5u to FieldSourceRescoreResult.Failed(FieldRescoreFailure.MODEL_UNAVAILABLE), results.poll(awaitSeconds, TimeUnit.SECONDS))
        // Offers racing stop: each is either scored before the sentinel or refused, never stranded.
        val offered = 1..20
        val offering = Thread { for (requestId in offered) bridge.offerRescore(request(requestId.toUInt(), null)) { results.put(requestId.toUInt() to it) } }
        offering.start()
        bridge.stop()
        offering.join(TimeUnit.SECONDS.toMillis(awaitSeconds))
        val answered = List(offered.count()) { assertNotNull(results.poll(awaitSeconds, TimeUnit.SECONDS), "every offer answered") }
        assertEquals(offered.map { it.toUInt() }.toSet(), answered.map { it.first }.toSet())
        assertEquals(null, results.poll(100, TimeUnit.MILLISECONDS), "exactly one answer each")
    }

    private companion object {
        const val AUDIBLE_ENERGY = 0.01
        const val NOISE_FLOOR_SAMPLE = 0.001f
    }
}
