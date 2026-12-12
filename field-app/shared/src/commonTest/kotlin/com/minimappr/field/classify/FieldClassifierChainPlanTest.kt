package com.minimappr.field.classify

import com.minimappr.field.ffi.FieldChirpScheduleMode
import com.minimappr.field.ffi.FieldChirpWaveformKind
import com.minimappr.field.ffi.FieldChirpWaveformSpec
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.ffi.FieldSessionClassifierMember
import com.minimappr.field.ffi.FieldSessionSettings
import com.minimappr.field.ffi.FieldStage1Mode
import com.minimappr.field.ffi.defaultFieldPhoneClassifierChainJson
import com.minimappr.field.ffi.parseFieldPhoneClassifierChain
import com.minimappr.field.ffi.setChainMemberEnabled
import com.minimappr.field.models.FieldModelMemberIds
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull

class FieldClassifierChainPlanTest {
    private fun chainWithDroneDetection(): String {
        val withYamnet = setChainMemberEnabled(defaultFieldPhoneClassifierChainJson(), FieldModelMemberIds.YAMNET, true)
        return setChainMemberEnabled(withYamnet, FieldModelMemberIds.DRONE_HEAD, true)
    }

    @Test
    fun kotlinModelIdsAndMemberIdsMatchTheRustRegistry() {
        val members = parseFieldPhoneClassifierChain(defaultFieldPhoneClassifierChainJson()).members.associate { it.memberId to it.classifierModelId }
        assertEquals(
            mapOf(
                FieldModelMemberIds.BIRDNET to FieldClassifierModelIds.BIRDNET,
                FieldModelMemberIds.YAMNET to FieldClassifierModelIds.YAMNET,
                FieldModelMemberIds.DRONE_HEAD to FieldClassifierModelIds.DRONE_HEAD,
            ),
            members,
        )
    }

    @Test
    fun defaultChainRunsBirdnetAloneAtThePhoneThreshold() {
        val plan = FieldClassifierChainPlan.fromChainJson(defaultFieldPhoneClassifierChainJson())
        assertEquals(listOf(FieldModelMemberIds.BIRDNET), plan.members.map { it.memberId })
        assertEquals(0.25, plan.members.single().minConfidence, 1e-9)
        assertNull(plan.members.single().parentMemberId)
    }

    @Test
    fun droneDetectionRunsYamnetThenTheHeadReadingItsEmbeddings() {
        val plan = FieldClassifierChainPlan.fromChainJson(chainWithDroneDetection())
        assertEquals(listOf(FieldModelMemberIds.BIRDNET, FieldModelMemberIds.YAMNET, FieldModelMemberIds.DRONE_HEAD), plan.members.map { it.memberId })
        val droneHead = plan.members.last()
        assertEquals(FieldModelMemberIds.YAMNET, droneHead.parentMemberId)
        assertEquals(FieldClassifierModelIds.DRONE_HEAD, droneHead.classifierModelId)
        assertEquals(0.5, droneHead.embeddingHeadGates.minConfidence, 1e-9)
        assertEquals(0.2, droneHead.embeddingHeadGates.minFrameFraction!!, 1e-9)
    }

    @Test
    fun offDutyYamnetSkipsYamnetAndTheHeadReadingItButKeepsBirdnet() {
        val plan = FieldClassifierChainPlan.fromChainJson(chainWithDroneDetection())
        assertEquals(plan.members, plan.membersOnDuty(emptySet()))
        assertEquals(listOf(FieldModelMemberIds.BIRDNET), plan.membersOnDuty(setOf(FieldClassifierModelIds.YAMNET)).map { it.memberId })
        assertEquals(
            listOf(FieldModelMemberIds.YAMNET, FieldModelMemberIds.DRONE_HEAD),
            plan.membersOnDuty(setOf(FieldClassifierModelIds.BIRDNET)).map { it.memberId },
        )
    }

    @Test
    fun aDroneHeadWhoseParentIsOffIsNotEnabled() {
        val headOnly = setChainMemberEnabled(defaultFieldPhoneClassifierChainJson(), FieldModelMemberIds.DRONE_HEAD, true)
        assertEquals(listOf(FieldModelMemberIds.BIRDNET), FieldClassifierChainPlan.fromChainJson(headOnly).members.map { it.memberId })
    }

    @Test
    fun sessionSettingsPlanDropsLocallyMissingModelsAndTakesTheHostsGates() {
        val settings = sessionSettings(
            members = listOf(
                FieldSessionClassifierMember(FieldClassifierModelIds.BIRDNET, 0.3f, null, null, null),
                FieldSessionClassifierMember(FieldClassifierModelIds.YAMNET, 0.4f, null, null, null),
                FieldSessionClassifierMember(FieldClassifierModelIds.DRONE_HEAD, 0.6f, 0.25f, 0.1f, null),
            ),
            locallyMissing = listOf(FieldClassifierModelIds.BIRDNET),
        )
        val plan = FieldClassifierChainPlan.fromSessionSettings(settings)
        assertEquals(listOf(FieldModelMemberIds.YAMNET, FieldModelMemberIds.DRONE_HEAD), plan.members.map { it.memberId })
        assertEquals(0.4, plan.members[0].minConfidence, 1e-6)
        assertEquals(FieldModelMemberIds.YAMNET, plan.members[1].parentMemberId)
        assertEquals(0.25, plan.members[1].minFrameFraction!!, 1e-6)
        assertEquals(0.1, plan.members[1].ambientMargin!!, 1e-6)
        assertNull(plan.members[1].minMeanConfidence)
    }

    @Test
    fun aSessionModelOutsideTheReferenceChainIsRefused() {
        val settings = sessionSettings(members = listOf(FieldSessionClassifierMember(99u, 0.3f, null, null, null)), locallyMissing = emptyList())
        assertFailsWith<IllegalArgumentException> { FieldClassifierChainPlan.fromSessionSettings(settings) }
    }

    private fun sessionSettings(members: List<FieldSessionClassifierMember>, locallyMissing: List<UShort>) = FieldSessionSettings(
        settingsEpoch = 1u,
        scheduleMode = FieldChirpScheduleMode.PERIODIC,
        periodicRoundIntervalMs = 10_000u,
        scheduleLeadTimeMs = 500u,
        slotDurationMs = 300u,
        coarseScheduleUncertaintyMs = 50u,
        waveform = FieldChirpWaveformSpec(FieldChirpWaveformKind.UP_DOWN_HYPERBOLIC, 12_000.0, 18_000.0, 0.05),
        airTemperatureC = 20.0,
        reportableSoundCategories = listOf(FieldReportableSoundCategory.BIRDS),
        stage1Modes = listOf(FieldStage1Mode.BIRDS),
        classifierMembers = members,
        locallyMissingClassifierModelIds = locallyMissing,
    )
}
