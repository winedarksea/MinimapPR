package com.minimappr.field.ui.settings

import com.minimappr.field.ffi.FieldChirpScheduleMode
import com.minimappr.field.ffi.FieldChirpWaveformKind
import com.minimappr.field.ffi.FieldReportableSoundCategory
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

    private fun Harness.category(category: FieldReportableSoundCategory) = state.soundCategories.categories.single { it.category == category }

    private fun Harness.member(memberId: String) =
        state.soundCategories.categories.flatMap { it.members }.first { it.memberId == memberId }

    @Test
    fun settingsShowCategoriesWithTheModelsEachNeedsAndOnlyBirdsByDefault() = runTest(UnconfinedTestDispatcher()) {
        val harness = harness()
        assertEquals(FieldReportableSoundCategory.entries, harness.state.soundCategories.categories.map { it.category })
        assertTrue(harness.category(FieldReportableSoundCategory.BIRDS).switchedOn)
        assertFalse(harness.category(FieldReportableSoundCategory.DRONE).switchedOn)
        assertEquals(listOf("birdnet"), harness.category(FieldReportableSoundCategory.BIRDS).members.map { it.memberId })
        assertEquals(listOf("yamnet", "drone_head"), harness.category(FieldReportableSoundCategory.DRONE).members.map { it.memberId })
        val gunshot = harness.category(FieldReportableSoundCategory.GUNSHOT_EXPLOSION)
        assertEquals(listOf("yamnet"), gunshot.members.map { it.memberId })
        assertTrue(gunshot.experimental && gunshot.supportingText.startsWith("Experimental"))
    }

    @Test
    fun memberRowsShowWhatTheSelectedCategoriesRunNotTheSavedChainSwitches() = runTest(UnconfinedTestDispatcher()) {
        // Saved chain runs the drone pair with BirdNET off; the selection is birds only.
        val disagreeingChain = "birdnet||0|0.3;yamnet||1|0.25;drone_head|yamnet|1|0.5"
        val harness = harness(FieldSettingsTestFixtures.settings(chain = disagreeingChain))
        assertTrue(harness.member("birdnet").runsWithSelectedCategories)
        assertFalse(harness.member("yamnet").runsWithSelectedCategories)
        assertFalse(harness.member("drone_head").runsWithSelectedCategories)
        assertEquals(0.3, harness.member("birdnet").minimumConfidence, "thresholds still come from the saved chain")
    }

    @Test
    fun switchingDroneOnSavesTheCategoryAndSwitchesItsModelsInTheChain() = runTest(UnconfinedTestDispatcher()) {
        val harness = harness()
        harness.controller.onIntent(FieldSettingsIntent.SetSoundCategoryEnabled(FieldReportableSoundCategory.DRONE, true))
        advanceUntilIdle()
        assertEquals(listOf(FieldReportableSoundCategory.BIRDS, FieldReportableSoundCategory.DRONE), harness.saved.session.reportableSoundCategories)
        assertTrue(harness.savedChainMember("yamnet").switchedOn)
        assertTrue(harness.savedChainMember("drone_head").enabled)
        assertTrue(harness.savedChainMember("birdnet").switchedOn, "birds still selected")

        harness.controller.onIntent(FieldSettingsIntent.SetSoundCategoryEnabled(FieldReportableSoundCategory.GUNSHOT_EXPLOSION, true))
        harness.controller.onIntent(FieldSettingsIntent.SetSoundCategoryEnabled(FieldReportableSoundCategory.DRONE, false))
        advanceUntilIdle()
        assertTrue(harness.savedChainMember("yamnet").switchedOn, "gunshots still need YAMNet")
        assertFalse(harness.savedChainMember("drone_head").switchedOn)
        assertFalse(harness.category(FieldReportableSoundCategory.DRONE).switchedOn)
    }

    @Test
    fun theLastCategoryCannotBeSwitchedOffAndTheRefusalIsShown() = runTest(UnconfinedTestDispatcher()) {
        validator.rule = { settings ->
            if (settings.session.reportableSoundCategories.isEmpty()) listOf(FieldSettingViolation(FieldSettingField.REPORTABLE_SOUND_CATEGORIES, "choose one")) else emptyList()
        }
        val harness = harness()
        harness.controller.onIntent(FieldSettingsIntent.SetSoundCategoryEnabled(FieldReportableSoundCategory.BIRDS, false))
        advanceUntilIdle()
        assertEquals(listOf(FieldReportableSoundCategory.BIRDS), harness.saved.session.reportableSoundCategories)
        assertEquals("choose one", harness.state.soundCategories.selectionProblem)
    }

    @Test
    fun hostingOrSoloMarksSessionEditsAsApplyingNextSession() = runTest(UnconfinedTestDispatcher()) {
        val harness = harness()
        assertFalse(harness.state.soundCategories.editsApplyNextSession)
        authority.value = FieldSettingsSessionAuthority.ThisPhoneInSession
        advanceUntilIdle()
        assertTrue(harness.state.soundCategories.editsApplyNextSession)
        assertTrue(harness.state.chirps.sessionEditsApplyNextSession)
        harness.controller.onIntent(FieldSettingsIntent.SetSoundCategoryEnabled(FieldReportableSoundCategory.DRONE, true))
        advanceUntilIdle()
        assertTrue(FieldReportableSoundCategory.DRONE in harness.saved.session.reportableSoundCategories, "saved for the next session")
    }

    @Test
    fun acceptedThresholdEditIsSavedInTheChain() = runTest(UnconfinedTestDispatcher()) {
        val harness = harness()
        harness.controller.onIntent(FieldSettingsIntent.SetMemberMinimumConfidence("drone_head", 0.7))
        advanceUntilIdle()
        assertEquals(0.7, harness.savedChainMember("drone_head").minimumConfidence)
        assertEquals(0.7, harness.member("drone_head").minimumConfidence)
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
        val birdnet = harness.member("birdnet")
        assertEquals("birdnet threshold too high", birdnet.problem)
        assertEquals(0.25, birdnet.minimumConfidence)

        harness.controller.onIntent(FieldSettingsIntent.SetMemberMinimumConfidence("birdnet", 0.5))
        advanceUntilIdle()
        assertNull(harness.member("birdnet").problem, "an accepted edit clears the problem")
        assertEquals(0.5, harness.savedChainMember("birdnet").minimumConfidence)
    }

    @Test
    fun chainEditorRejectionIsShownOnTheMemberWithoutSaving() = runTest(UnconfinedTestDispatcher()) {
        val harness = harness()
        harness.controller.onIntent(FieldSettingsIntent.SetMemberMinimumConfidence("drone_head", 1.5))
        advanceUntilIdle()
        assertEquals(0.5, harness.savedChainMember("drone_head").minimumConfidence)
        assertEquals("confidence must be within 0..1", harness.member("drone_head").problem)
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
        assertTrue(state.soundCategories.readOnly)
        assertTrue(state.soundCategories.categories.none { it.switchEditable })
        assertTrue(state.soundCategories.categories.flatMap { it.members }.none { it.thresholdEditable })
        assertTrue(harness.category(FieldReportableSoundCategory.DRONE).switchedOn, "the host's categories, not this phone's saved ones")
        assertEquals(0.6, harness.member("drone_head").minimumConfidence)
        assertTrue(state.chirps.sessionValuesReadOnly)
        assertEquals(FieldChirpScheduleMode.SILENT_UNTIL_NEEDED, state.chirps.scheduleMode)
        assertEquals(FieldChirpWaveformKind.LINEAR_FM, state.chirps.waveformKind)
        assertEquals(5.0, state.chirps.airTemperatureC)

        harness.controller.onIntent(FieldSettingsIntent.SetScheduleMode(FieldChirpScheduleMode.SILENT_UNTIL_NEEDED))
        harness.controller.onIntent(FieldSettingsIntent.SetSoundCategoryEnabled(FieldReportableSoundCategory.DRONE, true))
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
        assertTrue(state.soundCategories.waitingForHostSettings)
        assertTrue(state.soundCategories.categories.isEmpty())
        assertTrue(state.chirps.waitingForHostSettings)
    }

    @Test
    fun leavingTheSessionMakesSettingsEditableAgain() = runTest(UnconfinedTestDispatcher()) {
        authority.value = FieldSettingsSessionAuthority.Host(FieldSettingsTestFixtures.hostValues)
        val harness = harness()
        authority.value = FieldSettingsSessionAuthority.ThisPhone
        advanceUntilIdle()
        assertFalse(harness.state.sessionSettingsAreHostControlled)
        assertFalse(harness.category(FieldReportableSoundCategory.DRONE).switchedOn, "back to this phone's saved selection")
        assertTrue(harness.category(FieldReportableSoundCategory.DRONE).switchEditable)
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
    fun leavingSavesWhatWasTyped() = runTest(UnconfinedTestDispatcher()) {
        val harness = harness()
        var left = 0
        harness.controller.onIntent(FieldSettingsIntent.EditPhoneName(" Attic "))
        harness.controller.onIntent(FieldSettingsIntent.EditRelayAddress("https://relay.example"))
        harness.controller.leave { left++ }
        advanceUntilIdle()
        assertEquals("Attic" to "https://relay.example", harness.saved.device.phoneName to harness.saved.device.relayUrl)
        harness.controller.leave { left++ }
        assertEquals(1, left, "a second tap must not leave the screen below too")
    }

    @Test
    fun leavingWithAValueThatCannotBeSavedSaysWhyAndASecondBackGivesItUp() = runTest(UnconfinedTestDispatcher()) {
        val harness = harness()
        validator.rule = { settings ->
            if (settings.device.relayUrl == "relay") listOf(FieldSettingViolation(FieldSettingField.RELAY_URL, "relay address must start with https://")) else emptyList()
        }
        var left = 0
        harness.controller.onIntent(FieldSettingsIntent.EditRelayAddress("relay"))
        harness.controller.leave { left++ }
        advanceUntilIdle()
        assertEquals(0, left)
        assertTrue("must start with https://" in harness.state.notSavedOnLeaving.orEmpty(), harness.state.notSavedOnLeaving)
        assertEquals("relay", harness.state.connection.relayAddressText)
        harness.controller.onIntent(FieldSettingsIntent.EditRelayAddress("relay2"))
        assertNull(harness.state.notSavedOnLeaving, "being corrected")
        harness.controller.onIntent(FieldSettingsIntent.EditRelayAddress("relay"))
        harness.controller.leave { left++ }
        assertEquals(1, left)
        assertNull(harness.saved.device.relayUrl)
    }

    @Test
    fun unreadableChainIsReportedNotHidden() = runTest(UnconfinedTestDispatcher()) {
        val section = harness(FieldSettingsTestFixtures.settings(chain = "not a chain")).state.soundCategories
        assertTrue(section.categories.all { it.members.isEmpty() })
        assertTrue(section.chainProblem!!.contains("malformed fake chain"))
    }
}
