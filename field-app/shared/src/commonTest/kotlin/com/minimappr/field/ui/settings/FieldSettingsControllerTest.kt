package com.minimappr.field.ui.settings

import com.minimappr.field.ffi.FieldChirpScheduleMode
import com.minimappr.field.ffi.FieldChirpWaveformKind
import com.minimappr.field.settings.FieldSettingField
import com.minimappr.field.settings.FieldSettingViolation
import com.minimappr.field.settings.FieldUserSettings
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.UnconfinedTestDispatcher
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

@OptIn(ExperimentalCoroutinesApi::class)
class FieldSettingsControllerTest {
    private val chainEditor = FakeClassifierChainEditor()
    private val validator = FakeFieldSettingsValidator()
    private val authority = MutableStateFlow<FieldSettingsSessionAuthority>(FieldSettingsSessionAuthority.ThisPhone)

    private class Harness(val controller: FieldSettingsController, val store: FakeFieldUserSettingsStore, val models: FakeFieldModelStore) {
        val state get() = controller.state.value
        val saved get() = store.settings.value
    }

    private fun TestScope.harness(initial: FieldUserSettings = FieldSettingsTestFixtures.settings()): Harness {
        val store = FakeFieldUserSettingsStore(initial, validator)
        val models = FakeFieldModelStore()
        val controller = FieldSettingsController(store, models, chainEditor, validator, authority, "1.2.3 (45)", backgroundScope)
        return Harness(controller, store, models)
    }

    private fun Harness.savedChainMember(memberId: String) =
        (chainEditor.parseMembers(saved.session.classifierChainJson) as ClassifierChainParseResult.Parsed).members.single { it.memberId == memberId }

    private fun Harness.group(groupId: String) = state.models.groups.single { it.groupId == groupId }

    @Test
    fun droneDetectionIsOneSwitchOverYamnetAndHeadAndOffByDefault() = runTest(UnconfinedTestDispatcher()) {
        val harness = harness()
        assertEquals(listOf("birdnet", "yamnet"), harness.state.models.groups.map { it.groupId })
        val drone = harness.group("yamnet")
        assertEquals("Drone detection", drone.title)
        assertEquals(listOf("yamnet", "drone_head"), drone.members.map { it.memberId })
        assertFalse(drone.switchedOn)
        assertTrue(harness.group("birdnet").switchedOn)
    }

    @Test
    fun togglingDroneDetectionSwitchesYamnetAndHeadTogether() = runTest(UnconfinedTestDispatcher()) {
        val harness = harness()
        harness.controller.onIntent(FieldSettingsIntent.SetModelGroupEnabled("yamnet", true))
        advanceUntilIdle()
        assertTrue(harness.savedChainMember("yamnet").switchedOn)
        assertTrue(harness.savedChainMember("drone_head").enabled)
        assertTrue(harness.group("yamnet").switchedOn)
        assertTrue(harness.savedChainMember("birdnet").switchedOn, "other groups untouched")

        harness.controller.onIntent(FieldSettingsIntent.SetModelGroupEnabled("yamnet", false))
        advanceUntilIdle()
        assertFalse(harness.savedChainMember("yamnet").switchedOn)
        assertFalse(harness.savedChainMember("drone_head").switchedOn)
        assertFalse(harness.group("yamnet").switchedOn)
    }

    @Test
    fun acceptedThresholdEditIsSavedInTheChain() = runTest(UnconfinedTestDispatcher()) {
        val harness = harness()
        harness.controller.onIntent(FieldSettingsIntent.SetMemberMinimumConfidence("drone_head", 0.7))
        advanceUntilIdle()
        assertEquals(0.7, harness.savedChainMember("drone_head").minimumConfidence)
        assertEquals(0.7, harness.group("yamnet").members.single { it.memberId == "drone_head" }.minimumConfidence)
    }

    @Test
    fun thresholdRejectedByValidatorShowsInlineOnThatMemberAndKeepsSavedValue() = runTest(UnconfinedTestDispatcher()) {
        validator.rule = { settings ->
            val birdnet = (chainEditor.parseMembers(settings.session.classifierChainJson) as ClassifierChainParseResult.Parsed)
                .members.single { it.memberId == "birdnet" }
            if (birdnet.minimumConfidence > 0.9) listOf(FieldSettingViolation(FieldSettingField.CLASSIFIER_CHAIN_JSON, "birdnet threshold too high")) else emptyList()
        }
        val harness = harness()
        harness.controller.onIntent(FieldSettingsIntent.SetMemberMinimumConfidence("birdnet", 0.95))
        advanceUntilIdle()
        assertEquals(0.25, harness.savedChainMember("birdnet").minimumConfidence)
        val birdnetGroup = harness.group("birdnet")
        assertEquals("birdnet threshold too high", birdnetGroup.problem)
        assertEquals(0.25, birdnetGroup.members.single().minimumConfidence)

        harness.controller.onIntent(FieldSettingsIntent.SetMemberMinimumConfidence("birdnet", 0.5))
        advanceUntilIdle()
        assertNull(harness.group("birdnet").problem, "an accepted edit clears the problem")
        assertEquals(0.5, harness.savedChainMember("birdnet").minimumConfidence)
    }

    @Test
    fun chainEditorRejectionIsShownOnTheMemberWithoutSaving() = runTest(UnconfinedTestDispatcher()) {
        val harness = harness()
        harness.controller.onIntent(FieldSettingsIntent.SetMemberMinimumConfidence("drone_head", 1.5))
        advanceUntilIdle()
        assertEquals(0.5, harness.savedChainMember("drone_head").minimumConfidence)
        assertEquals("confidence must be within 0..1", harness.group("yamnet").members.single { it.memberId == "drone_head" }.problem)
    }

    @Test
    fun rejectedIntervalShowsInlineUnderTheControl() = runTest(UnconfinedTestDispatcher()) {
        validator.rule = { settings ->
            if (settings.session.periodicRoundIntervalMs < 2_000) listOf(FieldSettingViolation(FieldSettingField.PERIODIC_ROUND_INTERVAL_MS, "periodic interval below 2000 ms")) else emptyList()
        }
        val harness = harness()
        harness.controller.onIntent(FieldSettingsIntent.SetPeriodicRoundIntervalMs(500))
        advanceUntilIdle()
        assertEquals(10_000, harness.saved.session.periodicRoundIntervalMs)
        val problemKey = FieldSettingsInlineProblemKey.Setting(FieldSettingField.PERIODIC_ROUND_INTERVAL_MS)
        assertEquals("periodic interval below 2000 ms", harness.state.chirps.problems[problemKey])

        harness.controller.onIntent(FieldSettingsIntent.SetPeriodicRoundIntervalMs(15_000))
        advanceUntilIdle()
        assertEquals(15_000, harness.saved.session.periodicRoundIntervalMs)
        assertNull(harness.state.chirps.problems[problemKey])
    }

    @Test
    fun sliderRangesComeFromValidatorLimits() = runTest(UnconfinedTestDispatcher()) {
        val chirps = harness().state.chirps
        assertEquals(2_000.0, chirps.periodicRoundIntervalRangeMs.minimum)
        assertEquals(-40.0, chirps.airTemperatureRangeC.minimum)
        assertEquals(60.0, chirps.airTemperatureRangeC.maximum)
        assertEquals(0.0, chirps.chirpPeakRangeDbfs.maximum)
        assertTrue(chirps.bandRangeHz.maximum < 24_000.0, "band stays strictly below the exclusive limit")
    }

    @Test
    fun joinedSessionShowsHostValuesReadOnlyAndIgnoresSessionEdits() = runTest(UnconfinedTestDispatcher()) {
        authority.value = FieldSettingsSessionAuthority.Host(FieldSettingsTestFixtures.hostValues)
        val harness = harness()
        val state = harness.state
        assertTrue(state.sessionSettingsAreHostControlled)
        assertTrue(state.models.readOnly)
        assertTrue(state.models.groups.none { it.switchEditable })
        assertTrue(state.models.groups.flatMap { it.members }.none { it.thresholdEditable })
        assertTrue(harness.group("yamnet").switchedOn, "the host's chain, not this phone's saved one")
        assertEquals(0.6, harness.group("yamnet").members.single { it.memberId == "drone_head" }.minimumConfidence)
        assertTrue(state.chirps.sessionValuesReadOnly)
        assertEquals(FieldChirpScheduleMode.SILENT_UNTIL_NEEDED, state.chirps.scheduleMode)
        assertEquals(FieldChirpWaveformKind.LINEAR_FM, state.chirps.waveformKind)
        assertEquals(5.0, state.chirps.airTemperatureC)

        harness.controller.onIntent(FieldSettingsIntent.SetScheduleMode(FieldChirpScheduleMode.SILENT_UNTIL_NEEDED))
        harness.controller.onIntent(FieldSettingsIntent.SetModelGroupEnabled("yamnet", true))
        harness.controller.onIntent(FieldSettingsIntent.SetMemberMinimumConfidence("birdnet", 0.5))
        advanceUntilIdle()
        assertEquals(0, harness.store.updateCount, "session-wide edits are dropped while the host controls them")

        harness.controller.onIntent(FieldSettingsIntent.SetChirpPeakDbfs(-10.0))
        harness.controller.onIntent(FieldSettingsIntent.StartModelDownload("birdnet"))
        advanceUntilIdle()
        assertEquals(-10.0, harness.saved.device.chirpPeakDbfs, "volume is per phone")
        assertEquals(listOf("download:birdnet"), harness.models.calls, "model files are per phone")
    }

    @Test
    fun joinedSessionWaitsForHostValuesInsteadOfShowingOwnOnes() = runTest(UnconfinedTestDispatcher()) {
        authority.value = FieldSettingsSessionAuthority.Host(hostValues = null)
        val state = harness().state
        assertTrue(state.models.waitingForHostSettings)
        assertTrue(state.models.groups.isEmpty())
        assertTrue(state.chirps.waitingForHostSettings)
    }

    @Test
    fun leavingTheSessionMakesSettingsEditableAgain() = runTest(UnconfinedTestDispatcher()) {
        authority.value = FieldSettingsSessionAuthority.Host(FieldSettingsTestFixtures.hostValues)
        val harness = harness()
        authority.value = FieldSettingsSessionAuthority.ThisPhone
        advanceUntilIdle()
        assertFalse(harness.state.sessionSettingsAreHostControlled)
        assertFalse(harness.group("yamnet").switchedOn, "back to this phone's saved chain")
        assertTrue(harness.group("yamnet").switchEditable)
    }

    @Test
    fun phoneNameDraftIsCappedAndSavedTrimmedOnCommit() = runTest(UnconfinedTestDispatcher()) {
        val harness = harness()
        harness.controller.onIntent(FieldSettingsIntent.EditPhoneName(" Kitchen window seat"))
        assertEquals(" Kitchen w", harness.state.phone.phoneNameText, "capped at limits.phoneNameMaximumCharacters")
        assertEquals("Pixel", harness.saved.device.phoneName, "typing alone does not save")
        harness.controller.onIntent(FieldSettingsIntent.CommitPhoneName)
        advanceUntilIdle()
        assertEquals("Kitchen w", harness.saved.device.phoneName)
        assertEquals("Kitchen w", harness.state.phone.phoneNameText)
    }

    @Test
    fun blankRelayAddressMeansTheBuiltInRelay() = runTest(UnconfinedTestDispatcher()) {
        val harness = harness()
        harness.controller.onIntent(FieldSettingsIntent.EditRelayAddress(" https://relay.example "))
        harness.controller.onIntent(FieldSettingsIntent.CommitRelayAddress)
        advanceUntilIdle()
        assertEquals("https://relay.example", harness.saved.device.relayUrl)
        harness.controller.onIntent(FieldSettingsIntent.EditRelayAddress("  "))
        harness.controller.onIntent(FieldSettingsIntent.CommitRelayAddress)
        advanceUntilIdle()
        assertNull(harness.saved.device.relayUrl)
    }

    @Test
    fun unreadableChainIsReportedNotHidden() = runTest(UnconfinedTestDispatcher()) {
        val models = harness(FieldSettingsTestFixtures.settings(chain = "not a chain")).state.models
        assertTrue(models.groups.isEmpty())
        assertTrue(models.chainProblem!!.contains("malformed fake chain"))
    }
}
