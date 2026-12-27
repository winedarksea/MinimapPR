package com.minimappr.field.classify

import com.minimappr.field.FieldClassifierConfiguration
import com.minimappr.field.ffi.sessionLabelId
import com.minimappr.field.json.jsonObject
import com.minimappr.field.models.FieldModelMemberIds
import com.minimappr.field.testsupport.FakeFieldSpeciesClassifier
import java.util.Collections
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class FieldClassifierChainWorkerTest {
    private val awaitSeconds = 5L
    private val owlRow = 4_242
    private val birdnetWindow = 32
    private val yamnetWindow = 16
    private val configuration = FieldClassifierConfiguration(windowSampleCount = birdnetWindow, rankedSpeciesCount = 3)
    private val chainConfiguration = FieldClassifierChainConfiguration(yamnetWindowSampleCount = yamnetWindow, rankedSoundEventCount = 2)
    private val robin = ScoredSpecies(11173, "American Robin", "Turdus migratorius", 0.81f)
    private val classMap = YamnetClassMap.parse(sequenceOf("index,mid,display_name", "0,/m/09x0r,Speech", "1,/m/015p6,Bird", "2,/m/02mk9,Engine"))
    private val droneLabels = FieldEmbeddingHeadLabels(listOf("ambient", "drone", "coyote"), "ambient")
    private val embeddingFrameCount = 2
    private val embeddingDimension = 4

    private val birdnetPlan = FieldClassifierChainMemberPlan(FieldModelMemberIds.BIRDNET, FieldClassifierModelIds.BIRDNET, 0.25)
    private val yamnetPlan = FieldClassifierChainMemberPlan(FieldModelMemberIds.YAMNET, FieldClassifierModelIds.YAMNET, 0.25)
    private val droneHeadPlan = FieldClassifierChainMemberPlan(
        FieldModelMemberIds.DRONE_HEAD, FieldClassifierModelIds.DRONE_HEAD, minConfidence = 0.5, minFrameFraction = 0.2,
        parentMemberId = FieldModelMemberIds.YAMNET,
    )
    private val fullPlan = FieldClassifierChainPlan(listOf(birdnetPlan, yamnetPlan, droneHeadPlan))

    private val birdnet = FakeFieldSpeciesClassifier(windowSampleCount = birdnetWindow, scoreWindow = { listOf(robin) })
    private val yamnet = FakeSoundEventClassifier(
        classMap, yamnetWindow,
        scoreWindow = { floatArrayOf(0.1f, 0.6f, 0.3f) },
        embeddingsFor = { FieldEmbeddingFrames(FloatArray(embeddingFrameCount * embeddingDimension) { 0.5f }, embeddingFrameCount, embeddingDimension) },
    )
    private var droneRows = floatArrayOf(0.05f, 0.9f, 0.05f)
    private val droneHead = FakeEmbeddingHeadClassifier(droneLabels, probabilitiesFor = { frames ->
        FloatArray(frames.frameCount * droneLabels.labels.size) { droneRows[it % droneLabels.labels.size] }
    })
    private val stages = mapOf(
        FieldModelMemberIds.BIRDNET to FieldClassifierChainStage.Species(birdnet),
        FieldModelMemberIds.YAMNET to FieldClassifierChainStage.SoundEvents(yamnet),
        FieldModelMemberIds.DRONE_HEAD to FieldClassifierChainStage.EmbeddingHead(droneHead),
    )
    private val reports = LinkedBlockingQueue<FieldWindowClassificationReport>()
    private val pcmRequests: MutableList<UShort> = Collections.synchronizedList(mutableListOf())
    private var worker: FieldClassificationWorker? = null

    private fun startWorker(planSource: FieldClassifierChainPlanSource) = FieldClassificationWorker(
        planSource, { member -> stages.getValue(member.memberId) }, configuration, chainConfiguration, onWindowClassified = { reports.put(it) },
    ).also {
        worker = it
        it.start()
    }

    private fun pcmProvider(failForModel: UShort? = null) = FieldClassificationWindowPcmProvider { modelId ->
        pcmRequests += modelId
        check(modelId != failForModel) { "window evicted" }
        FloatArray(if (modelId == FieldClassifierModelIds.YAMNET) yamnetWindow else birdnetWindow)
    }

    private fun windowKey(index: Long) = FieldClassificationWindowKey(index, deviceSampleCount = 144_000)

    private fun FieldClassificationWorker.member(memberId: String) = status.value.members.single { it.memberId == memberId }

    @AfterTest
    fun stopWorker() = worker?.stop() ?: Unit

    @Test
    fun eachWindowRunsBirdnetThenYamnetThenTheDroneHeadAndReportsInEachLabelSpace() {
        val worker = startWorker(FieldClassifierChainPlanSource.fixed(fullPlan))
        assertTrue(worker.offerWindow(windowKey(0), pcmProvider()))
        val byMember = List(3) { assertNotNull(reports.poll(awaitSeconds, TimeUnit.SECONDS)) }.associateBy { it.memberId }
        assertEquals(listOf(FieldClassifierModelIds.BIRDNET, FieldClassifierModelIds.YAMNET), pcmRequests.toList(), "the drone head fetches no PCM")

        assertEquals(listOf(robin), byMember.getValue(FieldModelMemberIds.BIRDNET).reportedSpecies)
        val yamnetReport = byMember.getValue(FieldModelMemberIds.YAMNET)
        assertEquals(listOf("Bird", "Engine"), yamnetReport.rankedSpecies.map { it.commonName })
        assertEquals(listOf("Bird", "Engine"), yamnetReport.reportedSpecies.map { it.commonName }, "both at or above 0.25")
        assertEquals(sessionLabelId(FieldClassifierModelIds.YAMNET, 1u).toInt(), yamnetReport.reportedSpecies.first().labelId)
        assertTrue(yamnetReport.reportedSpecies.all { it.classifierModelId == FieldClassifierModelIds.YAMNET })

        val droneReport = byMember.getValue(FieldModelMemberIds.DRONE_HEAD)
        val drone = droneReport.reportedSpecies.single()
        assertEquals(sessionLabelId(FieldClassifierModelIds.DRONE_HEAD, 1u).toInt(), drone.labelId)
        assertEquals("drone", drone.scientificName)
        assertEquals(0.9f, drone.score, 1e-6f)
        assertEquals(embeddingFrameCount, droneHead.framesSeen?.frameCount, "the head reads YAMNet's embeddings")

        assertTrue(awaitCondition { !worker.status.value.windowInFlight })
        val status = worker.status.value
        assertEquals(1, status.classifiedWindowCount)
        assertEquals(listOf(FieldModelMemberIds.BIRDNET, FieldModelMemberIds.YAMNET, FieldModelMemberIds.DRONE_HEAD), status.members.map { it.memberId })
        assertTrue(status.members.all { it.classifiedWindowCount == 1L && it.windowsWithDetectionsCount == 1L && it.lastInferenceMilliseconds != null })
        assertEquals(status.members.sumOf { it.lastInferenceMilliseconds!! }, status.lastInferenceMilliseconds!!, 1e-9)
        assertIs<FieldClassifierAvailability.Ready>(status.availability)
    }

    /** The session's regional list reaches BirdNET before its ranked cut and threshold; YAMNet ignores it. */
    @Test
    fun theRegionalListRanksUncertainBirdnetRowsApartAndLeavesYamnetAlone() {
        val vagrant = ScoredSpecies(4_242, "Tawny Owl", "Strix aluco", 0.9f)
        val wren = ScoredSpecies(9_001, "Carolina Wren", "Thryothorus ludovicianus", 0.3f)
        val regionalBirdnet = FakeFieldSpeciesClassifier(windowSampleCount = birdnetWindow, scoreWindow = { listOf(vagrant, robin, wren) })
        val regionalStages = stages + (FieldModelMemberIds.BIRDNET to FieldClassifierChainStage.Species(regionalBirdnet))
        val narrowConfiguration = configuration.copy(rankedSpeciesCount = 2)
        val worker = FieldClassificationWorker(
            FieldClassifierChainPlanSource.fixed(FieldClassifierChainPlan(listOf(birdnetPlan, yamnetPlan))),
            { member -> regionalStages.getValue(member.memberId) }, narrowConfiguration, chainConfiguration,
            onWindowClassified = { reports.put(it) },
            birdnetRowAdmission = { FieldSpeciesRowAdmission { row, _ -> row != vagrant.labelId && row != 1 } },
        ).also {
            this.worker = it
            it.start()
        }
        assertTrue(worker.offerWindow(windowKey(0), pcmProvider()))
        val byMember = List(2) { assertNotNull(reports.poll(awaitSeconds, TimeUnit.SECONDS)) }.associateBy { it.memberId }
        val birdnetReport = byMember.getValue(FieldModelMemberIds.BIRDNET)
        assertEquals(listOf(robin, wren), birdnetReport.rankedSpecies, "the owl takes no ranked place")
        assertEquals(listOf(robin, wren), birdnetReport.reportedSpecies)
        assertEquals(listOf(vagrant), birdnetReport.uncertainSpecies, "and is a detection of its own")
        assertEquals(listOf("Bird", "Engine"), byMember.getValue(FieldModelMemberIds.YAMNET).rankedSpecies.map { it.commonName }, "row 1 of YAMNet is not a BirdNET row")
    }

    /** What one window reports when row [owlRow] is unlikely here, at each owl score. */
    private fun reportWithAnUnlikelyOwl(owlScore: Float, likely: ScoredSpecies?): FieldWindowClassificationReport {
        val owl = ScoredSpecies(owlRow, "Tawny Owl", "Strix aluco", owlScore)
        val classifier = FakeFieldSpeciesClassifier(windowSampleCount = birdnetWindow, scoreWindow = { listOfNotNull(owl, likely) })
        val worker = FieldClassificationWorker(
            FieldClassifierChainPlanSource.fixed(FieldClassifierChainPlan(listOf(birdnetPlan))),
            { FieldClassifierChainStage.Species(classifier) }, configuration, chainConfiguration, onWindowClassified = { reports.put(it) },
            birdnetRowAdmission = { FieldSpeciesRowAdmission { row, score -> row != owlRow || score >= 0.7f } },
        )
        worker.start()
        try {
            assertTrue(worker.offerWindow(windowKey(0), pcmProvider()))
            return assertNotNull(reports.poll(awaitSeconds, TimeUnit.SECONDS))
        } finally {
            worker.stop()
        }
    }

    @Test
    fun anUnlikelySpeciesIsReportedFromTheMembersThresholdAndDroppedJustUnderIt() {
        assertEquals(0.25, birdnetPlan.minConfidence)
        assertEquals(listOf(0.25f), reportWithAnUnlikelyOwl(0.25f, likely = null).uncertainSpecies.map { it.score })
        val under = reportWithAnUnlikelyOwl(0.249f, likely = null)
        assertTrue(under.uncertainSpecies.isEmpty() && under.reportedSpecies.isEmpty())
        val sure = reportWithAnUnlikelyOwl(0.7f, likely = null)
        assertEquals(listOf(owlRow), sure.reportedSpecies.map { it.labelId }, "from the unusual score it is an ordinary detection")
        assertTrue(sure.uncertainSpecies.isEmpty())
    }

    /** One species names a call, and a runner-up is not shown: the rule likely species have among themselves. */
    @Test
    fun anUnlikelySpeciesBesideALikelyOneIsReportedApartAndOnlyWhenItScoresHigher() {
        val lowScoreRobin = robin.copy(score = 0.4f)
        val above = reportWithAnUnlikelyOwl(0.6f, lowScoreRobin)
        assertEquals(listOf(lowScoreRobin), above.reportedSpecies)
        assertEquals(listOf(owlRow), above.uncertainSpecies.map { it.labelId })
        for (owlScore in listOf(0.4f, 0.3f)) {
            val below = reportWithAnUnlikelyOwl(owlScore, lowScoreRobin)
            assertEquals(listOf(lowScoreRobin), below.reportedSpecies)
            assertTrue(below.uncertainSpecies.isEmpty(), "owl at $owlScore")
        }
    }

    @Test
    fun anOffDutyModelIsSkippedForThatWindowOnlyAndStaysLoaded() {
        val worker = startWorker(FieldClassifierChainPlanSource.fixed(fullPlan))
        assertTrue(worker.offerWindow(windowKey(0), pcmProvider()))
        List(3) { assertNotNull(reports.poll(awaitSeconds, TimeUnit.SECONDS)) }
        assertTrue(awaitCondition { !worker.status.value.windowInFlight })
        pcmRequests.clear()

        // A clump partner runs YAMNet (and the drone head on it) this window.
        assertTrue(worker.offerWindow(windowKey(48_000), setOf(FieldClassifierModelIds.YAMNET), pcmProvider()))
        assertEquals(FieldModelMemberIds.BIRDNET, assertNotNull(reports.poll(awaitSeconds, TimeUnit.SECONDS)).memberId)
        assertTrue(awaitCondition { !worker.status.value.windowInFlight })
        assertEquals(listOf(FieldClassifierModelIds.BIRDNET), pcmRequests.toList())
        assertEquals(1L, worker.member(FieldModelMemberIds.YAMNET).classifiedWindowCount)
        assertEquals(0L, worker.member(FieldModelMemberIds.YAMNET).skippedUnavailableWindowCount, "off duty is not unavailability")
        assertIs<FieldClassifierAvailability.Ready>(worker.member(FieldModelMemberIds.YAMNET).availability, "an off-duty model stays loaded")
        assertEquals(1, droneHead.loadCount)
    }

    @Test
    fun theMemberThresholdGatesYamnetAndAnAmbientClipReportsNoDrone() {
        droneRows = floatArrayOf(0.9f, 0.05f, 0.05f)
        val strictYamnet = yamnetPlan.copy(minConfidence = 0.5)
        val worker = startWorker(FieldClassifierChainPlanSource.fixed(FieldClassifierChainPlan(listOf(strictYamnet, droneHeadPlan))))
        assertTrue(worker.offerWindow(windowKey(0), pcmProvider()))
        val byMember = List(2) { assertNotNull(reports.poll(awaitSeconds, TimeUnit.SECONDS)) }.associateBy { it.memberId }
        assertEquals(listOf("Bird"), byMember.getValue(FieldModelMemberIds.YAMNET).reportedSpecies.map { it.commonName })
        val droneReport = byMember.getValue(FieldModelMemberIds.DRONE_HEAD)
        assertTrue(droneReport.reportedSpecies.isEmpty(), "ambient wins: Rust decides unknown")
        assertEquals(listOf("drone", "coyote"), droneReport.rankedSpecies.map { it.scientificName }, "the negative class is not ranked")
        assertTrue(awaitCondition { worker.member(FieldModelMemberIds.DRONE_HEAD).classifiedWindowCount == 1L })
        assertEquals(0, worker.member(FieldModelMemberIds.DRONE_HEAD).windowsWithDetectionsCount)
    }

    @Test
    fun aDroneHeadWithoutYamnetInThePlanIsNeverLoaded() {
        val worker = startWorker(FieldClassifierChainPlanSource.fixed(FieldClassifierChainPlan(listOf(birdnetPlan, droneHeadPlan))))
        assertEquals(FieldClassifierAvailability.ParentMemberUnavailable(FieldModelMemberIds.YAMNET), worker.member(FieldModelMemberIds.DRONE_HEAD).availability)
        assertTrue(worker.offerWindow(windowKey(0), pcmProvider()))
        assertNotNull(reports.poll(awaitSeconds, TimeUnit.SECONDS))
        assertTrue(awaitCondition { worker.member(FieldModelMemberIds.DRONE_HEAD).skippedUnavailableWindowCount == 1L && !worker.status.value.windowInFlight })
        assertEquals(0, droneHead.loadCount)
        assertEquals(1, worker.status.value.classifiedWindowCount)
    }

    @Test
    fun aFailedYamnetFetchSkipsTheHeadButBirdnetStillReports() {
        val worker = startWorker(FieldClassifierChainPlanSource.fixed(fullPlan))
        assertTrue(worker.offerWindow(windowKey(0), pcmProvider(failForModel = FieldClassifierModelIds.YAMNET)))
        assertEquals(FieldModelMemberIds.BIRDNET, assertNotNull(reports.poll(awaitSeconds, TimeUnit.SECONDS)).memberId)
        assertTrue(awaitCondition { !worker.status.value.windowInFlight })
        val status = worker.status.value
        assertEquals(1, status.classifiedWindowCount)
        assertEquals(1, status.pcmUnavailableWindowCount)
        assertEquals(1, worker.member(FieldModelMemberIds.YAMNET).pcmUnavailableWindowCount)
        assertEquals(1, worker.member(FieldModelMemberIds.DRONE_HEAD).skippedUnavailableWindowCount)
        assertEquals(0, droneHead.loadCount, "no load for a window the head cannot use")
    }

    @Test
    fun aMissingYamnetModelIsReportedNotAvailableAndBirdnetRunsAlone() {
        val missingYamnet = FakeSoundEventClassifier(classMap, yamnetWindow, { FloatArray(3) }, { FieldEmbeddingFrames(FloatArray(0), 0, 1) }, modelPresent = false)
        val worker = FieldClassificationWorker(
            FieldClassifierChainPlanSource.fixed(fullPlan),
            { member -> if (member.memberId == FieldModelMemberIds.YAMNET) FieldClassifierChainStage.SoundEvents(missingYamnet) else stages.getValue(member.memberId) },
            configuration, chainConfiguration, onWindowClassified = { reports.put(it) },
        ).also { worker = it; it.start() }
        assertEquals(FieldClassifierAvailability.ModelMissing(listOf("yamnet/yamnet.onnx")), worker.member(FieldModelMemberIds.YAMNET).availability)
        assertTrue(worker.offerWindow(windowKey(0), pcmProvider()))
        assertEquals(FieldModelMemberIds.BIRDNET, assertNotNull(reports.poll(awaitSeconds, TimeUnit.SECONDS)).memberId)
        assertTrue(awaitCondition { !worker.status.value.windowInFlight })
        assertEquals(listOf(FieldClassifierModelIds.BIRDNET), pcmRequests.toList(), "no PCM for a member that cannot run")
        assertEquals(1, worker.member(FieldModelMemberIds.YAMNET).skippedUnavailableWindowCount)
        assertEquals(0, worker.status.value.skippedUnavailableWindowCount, "the window still ran a member")
    }

    @Test
    fun thePlanIsReadPerWindowAndADepartedMemberIsReleased() {
        var plan = FieldClassifierChainPlan.EMPTY
        val worker = startWorker { plan }
        assertEquals(FieldClassifierAvailability.NoChainMembers, worker.status.value.availability)
        assertTrue(worker.offerWindow(windowKey(0), pcmProvider()))
        assertTrue(awaitCondition { worker.status.value.skippedUnavailableWindowCount == 1L && !worker.status.value.windowInFlight })

        plan = FieldClassifierChainPlan(listOf(birdnetPlan, yamnetPlan))
        assertTrue(worker.offerWindow(windowKey(48_000), pcmProvider()))
        repeat(2) { assertNotNull(reports.poll(awaitSeconds, TimeUnit.SECONDS)) }
        assertTrue(awaitCondition { !worker.status.value.windowInFlight })
        assertTrue(yamnet.loaded)

        plan = FieldClassifierChainPlan(listOf(birdnetPlan))
        assertTrue(worker.offerWindow(windowKey(96_000), pcmProvider()))
        assertNotNull(reports.poll(awaitSeconds, TimeUnit.SECONDS))
        assertTrue(awaitCondition { !worker.status.value.windowInFlight })
        assertEquals(1, yamnet.releaseCount, "YAMNet left the plan: its model is freed")
        assertEquals(listOf(FieldModelMemberIds.BIRDNET), worker.status.value.members.map { it.memberId })
        worker.stop()
        assertEquals(1, birdnet.releaseCount)
    }

    @Test
    fun aBirdnetLengthWindowSentToYamnetFailsInsteadOfMisScoring() {
        val worker = startWorker(FieldClassifierChainPlanSource.fixed(FieldClassifierChainPlan(listOf(yamnetPlan))))
        // An un-updated caller returns the 32 kHz window for every model id.
        assertTrue(worker.offerWindow(windowKey(0)) { FloatArray(birdnetWindow) })
        assertTrue(awaitCondition { worker.status.value.failedWindowCount == 1L && !worker.status.value.windowInFlight })
        assertEquals(1, worker.member(FieldModelMemberIds.YAMNET).failedWindowCount)
    }

    @Test
    fun memberStatusJsonListsEveryMemberWithItsCounters() {
        val worker = startWorker(FieldClassifierChainPlanSource.fixed(fullPlan))
        assertTrue(worker.offerWindow(windowKey(0), pcmProvider()))
        repeat(3) { assertNotNull(reports.poll(awaitSeconds, TimeUnit.SECONDS)) }
        assertTrue(awaitCondition { !worker.status.value.windowInFlight })
        val json = jsonObject { putClassifierChainMembers(worker.status.value) }
        assertTrue(json.startsWith("{\"members\":[{\"member_id\":\"birdnet\",\"classifier_model_id\":3,\"state\":\"ready\",\"windows_classified\":1"), json)
        assertTrue(json.contains("\"member_id\":\"drone_head\",\"classifier_model_id\":5"), json)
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
