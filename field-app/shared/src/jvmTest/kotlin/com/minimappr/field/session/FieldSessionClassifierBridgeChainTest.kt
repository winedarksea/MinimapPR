package com.minimappr.field.session

import com.minimappr.field.FieldClassifierConfiguration
import com.minimappr.field.classify.FakeEmbeddingHeadClassifier
import com.minimappr.field.classify.FakeSoundEventClassifier
import com.minimappr.field.classify.FieldClassifierChainConfiguration
import com.minimappr.field.classify.FieldClassifierChainMemberPlan
import com.minimappr.field.classify.FieldClassifierChainPlan
import com.minimappr.field.classify.FieldClassifierChainPlanSource
import com.minimappr.field.classify.FieldClassifierChainStage
import com.minimappr.field.classify.FieldClassifierModelIds
import com.minimappr.field.classify.FieldEmbeddingFrames
import com.minimappr.field.classify.FieldEmbeddingHeadLabels
import com.minimappr.field.classify.ScoredSpecies
import com.minimappr.field.classify.YamnetClassMap
import com.minimappr.field.ffi.FieldClassificationWindow
import com.minimappr.field.models.FieldModelMemberIds
import com.minimappr.field.testsupport.FakeFieldSpeciesClassifier
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertSame

class FieldSessionClassifierBridgeChainTest {
    private val awaitSeconds = 5L
    private val birdnetWindow = 32
    private val yamnetWindow = 16

    @Test
    fun eachDetectingMemberIsReportedOnceWithTheWindowAndOneModelId() {
        val robin = ScoredSpecies(11173, "American Robin", "Turdus migratorius", 0.81f)
        val classMap = YamnetClassMap.parse(sequenceOf("index,mid,display_name", "0,/m/09x0r,Speech", "1,/m/015p6,Bird"))
        val labels = FieldEmbeddingHeadLabels(listOf("ambient", "drone"), "ambient")
        val stages = mapOf(
            FieldModelMemberIds.BIRDNET to FieldClassifierChainStage.Species(FakeFieldSpeciesClassifier(windowSampleCount = birdnetWindow, scoreWindow = { listOf(robin) })),
            FieldModelMemberIds.YAMNET to FieldClassifierChainStage.SoundEvents(
                FakeSoundEventClassifier(classMap, yamnetWindow, { floatArrayOf(0.7f, 0.1f) }, { FieldEmbeddingFrames(FloatArray(4), 1, 4) }),
            ),
            // Ambient wins: the head classifies but detects nothing, so it is not reported.
            FieldModelMemberIds.DRONE_HEAD to FieldClassifierChainStage.EmbeddingHead(FakeEmbeddingHeadClassifier(labels, { floatArrayOf(0.95f, 0.05f) })),
        )
        val plan = FieldClassifierChainPlan(
            listOf(
                FieldClassifierChainMemberPlan(FieldModelMemberIds.BIRDNET, FieldClassifierModelIds.BIRDNET, 0.25),
                FieldClassifierChainMemberPlan(FieldModelMemberIds.YAMNET, FieldClassifierModelIds.YAMNET, 0.25),
                FieldClassifierChainMemberPlan(FieldModelMemberIds.DRONE_HEAD, FieldClassifierModelIds.DRONE_HEAD, 0.5, parentMemberId = FieldModelMemberIds.YAMNET),
            ),
        )
        val reported = LinkedBlockingQueue<Pair<FieldClassificationWindow, List<ScoredSpecies>>>()
        val bridge = FieldSessionClassifierBridge(
            FieldClassifierChainPlanSource.fixed(plan),
            { member -> stages.getValue(member.memberId) },
            FieldClassifierConfiguration(windowSampleCount = birdnetWindow),
            FieldClassifierChainConfiguration(yamnetWindowSampleCount = yamnetWindow),
        ) { window, species -> reported.put(window to species) }
        val window = FieldClassificationWindow(48_000u, 144_000u, 12f, 2_000f, 6_000f, null, emptyList())
        bridge.start()
        try {
            bridge.offerClassificationWindow(window) { modelId -> FloatArray(if (modelId == FieldClassifierModelIds.YAMNET) yamnetWindow else birdnetWindow) }
            val (birdnetWindowSeen, birdnetSpecies) = assertNotNull(reported.poll(awaitSeconds, TimeUnit.SECONDS))
            val (yamnetWindowSeen, yamnetSpecies) = assertNotNull(reported.poll(awaitSeconds, TimeUnit.SECONDS))
            assertSame(window, birdnetWindowSeen)
            assertSame(window, yamnetWindowSeen)
            assertEquals(listOf(robin), birdnetSpecies)
            assertEquals(listOf(FieldClassifierModelIds.YAMNET), yamnetSpecies.map { it.classifierModelId }.distinct())
            assertEquals(listOf("Speech"), yamnetSpecies.map { it.commonName })
            assertNull(reported.poll(WAIT_FOR_NO_THIRD_REPORT_MILLISECONDS, TimeUnit.MILLISECONDS))
        } finally {
            bridge.stop()
        }
    }

    private companion object {
        const val WAIT_FOR_NO_THIRD_REPORT_MILLISECONDS = 200L
    }
}
