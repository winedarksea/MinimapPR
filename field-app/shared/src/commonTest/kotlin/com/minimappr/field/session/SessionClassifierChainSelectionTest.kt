package com.minimappr.field.session

import com.minimappr.field.ffi.defaultFieldPhoneClassifierChainJson
import com.minimappr.field.models.FieldChainMemberModelState
import com.minimappr.field.models.FieldModelCatalog
import com.minimappr.field.models.FieldModelFileIntegrity
import com.minimappr.field.models.FieldModelFileSource
import com.minimappr.field.models.FieldModelFileState
import com.minimappr.field.models.FieldModelFileStatus
import com.minimappr.field.models.FieldModelMemberIds
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/** The `models` extra and the chain-derived model ids the device setup and host session settings carry. */
class SessionClassifierChainSelectionTest {
    private fun launch(models: List<String>?, chainJson: String? = null) = SessionLaunchParameters(
        role = SessionLaunchRole.HOST, airTemperatureC = 20.0, runId = "run", classifierChainJson = chainJson, enabledClassifierMembers = models,
    )

    @Test
    fun noSelectionKeepsTheDefaultChainBirdnetOnly() {
        val chainJson = launch(models = null).effectiveClassifierChainJson()
        assertEquals(defaultFieldPhoneClassifierChainJson(), chainJson)
        assertEquals(listOf(FieldModelMemberIds.BIRDNET), enabledClassifierMemberIds(chainJson))
        assertEquals(listOf<UShort>(3u), hostSessionClassifierMembers(chainJson).map { it.classifierModelId })
    }

    @Test
    fun selectionSwitchesExactlyTheListedMembersByIdOrModelId() {
        val drone = launch(models = listOf("yamnet", "5")).effectiveClassifierChainJson()
        assertEquals(listOf(FieldModelMemberIds.YAMNET, FieldModelMemberIds.DRONE_HEAD), enabledClassifierMemberIds(drone))
        assertEquals(listOf<UShort>(4u, 5u), hostSessionClassifierMembers(drone).map { it.classifierModelId })
        assertEquals(emptyList(), enabledClassifierMemberIds(launch(models = emptyList()).effectiveClassifierChainJson()))
    }

    @Test
    fun aChainStageWithoutItsParentDoesNotRun() {
        val headOnly = launch(models = listOf("drone_head")).effectiveClassifierChainJson()
        assertEquals(emptyList(), enabledClassifierMemberIds(headOnly))
    }

    @Test
    fun unknownMemberFailsTheLaunchInsteadOfBeingIgnored() {
        val failure = assertFailsWith<IllegalArgumentException> { launch(models = listOf("birdnet", "owl_finder")).effectiveClassifierChainJson() }
        assertTrue(failure.message!!.contains("owl_finder") && failure.message!!.contains("birdnet (3)"), failure.message)
    }

    @Test
    fun availableModelIdsAreTheReadyMembersOnly() {
        val ready = FieldModelFileState.Ready(FieldModelFileSource.EXTERNALLY_PUSHED, FieldModelFileIntegrity.SHA256_VERIFIED)
        val states = FieldModelCatalog.members.map { manifest ->
            val state = if (manifest.memberId == FieldModelMemberIds.YAMNET) FieldModelFileState.Missing else ready
            FieldChainMemberModelState(manifest, manifest.files.map { FieldModelFileStatus(it, state, 0L, 0L) })
        }
        assertEquals(listOf<UShort>(3u, 5u), availableClassifierModelIds(states, defaultFieldPhoneClassifierChainJson()))
    }
}
