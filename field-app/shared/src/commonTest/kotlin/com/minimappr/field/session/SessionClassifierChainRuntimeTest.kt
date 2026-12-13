package com.minimappr.field.session

import com.minimappr.field.classify.FieldClassifierAvailability
import com.minimappr.field.classify.FieldClassifierChainPlan
import com.minimappr.field.classify.FieldClassifierModelIds
import com.minimappr.field.ffi.FieldChirpScheduleMode
import com.minimappr.field.ffi.FieldChirpWaveformKind
import com.minimappr.field.ffi.FieldChirpWaveformSpec
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.ffi.FieldSessionSettings
import com.minimappr.field.ffi.FieldStage1Mode
import com.minimappr.field.ffi.defaultFieldPhoneClassifierChainJson
import com.minimappr.field.ffi.fieldPhoneChainSessionMembers
import com.minimappr.field.ffi.setChainMemberEnabled
import com.minimappr.field.models.FieldChainMemberModelManifest
import com.minimappr.field.models.FieldChainMemberModelState
import com.minimappr.field.models.FieldModelFileIntegrity
import com.minimappr.field.models.FieldModelFileSource
import com.minimappr.field.models.FieldModelFileState
import com.minimappr.field.models.FieldModelFileStatus
import com.minimappr.field.models.FieldModelLicence
import com.minimappr.field.models.FieldModelManifestFile
import com.minimappr.field.models.FieldModelMemberIds
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class SessionClassifierChainRuntimeTest {
    private val birdnetOnlyChain = defaultFieldPhoneClassifierChainJson()
    private val droneOnlyChain = setChainMemberEnabled(
        setChainMemberEnabled(setChainMemberEnabled(birdnetOnlyChain, FieldModelMemberIds.BIRDNET, false), FieldModelMemberIds.YAMNET, true),
        FieldModelMemberIds.DRONE_HEAD,
        true,
    )

    @Test
    fun canClassifyFollowsTheMembersThisPhoneWouldRun() {
        val yamnetOnly = listOf(FieldClassifierModelIds.YAMNET)
        // Host / solo: only their own enabled members count.
        assertFalse(classifierCanRunHere(SessionLaunchRole.HOST, birdnetOnlyChain, yamnetOnly))
        assertTrue(classifierCanRunHere(SessionLaunchRole.SOLO_CAPTURE, droneOnlyChain, yamnetOnly))
        // Joiner: the host decides, so any Ready model qualifies.
        assertTrue(classifierCanRunHere(SessionLaunchRole.JOIN, birdnetOnlyChain, yamnetOnly))
        assertFalse(classifierCanRunHere(SessionLaunchRole.JOIN, birdnetOnlyChain, emptyList()))
    }

    @Test
    fun soloRunsItsLaunchChainAndSessionsFollowTheirSettings() {
        var settings: FieldSessionSettings? = null
        val solo = sessionClassifierChainPlanSource(SessionLaunchRole.SOLO_CAPTURE, droneOnlyChain) { error("solo never reads session settings") }
        assertEquals(listOf(FieldModelMemberIds.YAMNET, FieldModelMemberIds.DRONE_HEAD), solo.currentPlan().members.map { it.memberId })
        val joiner = sessionClassifierChainPlanSource(SessionLaunchRole.JOIN, droneOnlyChain) { settings }
        assertEquals(FieldClassifierChainPlan.EMPTY, joiner.currentPlan(), "nothing runs before the host's settings are adopted")
        settings = FieldSessionSettings(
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
            classifierMembers = fieldPhoneChainSessionMembers(birdnetOnlyChain),
            locallyMissingClassifierModelIds = emptyList(),
        )
        assertEquals(listOf(FieldModelMemberIds.BIRDNET), joiner.currentPlan().members.map { it.memberId })
    }

    @Test
    fun modelMissingStatusNamesEveryWantedMember() {
        fun member(memberId: String, ready: Boolean): FieldChainMemberModelState {
            val file = FieldModelManifestFile("$memberId.onnx", sizeBytes = null, sha256Hex = null, downloadUrl = null)
            val state = if (ready) FieldModelFileState.Ready(FieldModelFileSource.BUNDLED_ASSET, FieldModelFileIntegrity.UNPINNED_PRESENT) else FieldModelFileState.Missing
            return FieldChainMemberModelState(
                FieldChainMemberModelManifest(memberId, "$memberId model", listOf(file), FieldModelLicence("Apache-2.0", "test", distributionCaveat = null)),
                listOf(FieldModelFileStatus(file, state, bytesUsedOnDevice = 0, deletableBytes = 0)),
            )
        }
        val states = listOf(member(FieldModelMemberIds.BIRDNET, false), member(FieldModelMemberIds.YAMNET, true), member(FieldModelMemberIds.DRONE_HEAD, false))
        val host = modelMissingClassifierStatus(SessionLaunchRole.HOST, droneOnlyChain, states)
        assertEquals(listOf(FieldModelMemberIds.DRONE_HEAD), host.members.map { it.memberId })
        assertEquals(FieldClassifierAvailability.ModelMissing(listOf("drone_head/drone_head.onnx")), host.availability)
        val joiner = modelMissingClassifierStatus(SessionLaunchRole.JOIN, droneOnlyChain, states)
        assertEquals(listOf(FieldModelMemberIds.BIRDNET, FieldModelMemberIds.DRONE_HEAD), joiner.members.map { it.memberId })
    }
}
