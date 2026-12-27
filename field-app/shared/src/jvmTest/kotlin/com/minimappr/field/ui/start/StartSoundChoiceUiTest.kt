@file:OptIn(ExperimentalTestApi::class)

package com.minimappr.field.ui.start

import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.hasClickAction
import androidx.compose.ui.test.hasContentDescriptionExactly
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.models.FieldModelCatalog
import com.minimappr.field.models.FieldModelFileState
import com.minimappr.field.ui.FieldAppServices
import com.minimappr.field.ui.live.assertNothingCutOffAndEveryTargetLargeEnough
import com.minimappr.field.ui.live.runSmallPhoneUiTest
import com.minimappr.field.ui.settings.FakeFieldModelStore
import com.minimappr.field.ui.settings.FieldSettingsTestTags
import com.minimappr.field.ui.start.StartModelFixtures.memberState
import com.minimappr.field.ui.start.StartModelFixtures.ready
import kotlin.test.Test
import kotlin.test.assertEquals

/** Start says which sounds are named, and their choice is one tap away and one tap back. */
class StartSoundChoiceUiTest {
    private fun ComposeUiTest.openStart(yamnet: FieldModelFileState = ready): FieldAppServices {
        val models = FakeFieldModelStore(
            listOf(memberState(FieldModelCatalog.birdnet, ready), memberState(FieldModelCatalog.yamnet, yamnet), memberState(FieldModelCatalog.droneHead, ready)),
        )
        val services = startFlowTestServices(FakeSessionEntryCoordinator(), relayUrl = null).run {
            FieldAppServices(sessionEntry, settingsStore, models, settingsValidator, classifierChainEditor, appVersionText)
        }
        StartFlowUiHarness(this, services)
        waitForIdle()
        return services
    }

    private fun ComposeUiTest.switchDrones() {
        onNodeWithTag(FieldSettingsTestTags.soundCategorySwitch(FieldReportableSoundCategory.DRONE)).performScrollTo().performClick()
        waitForIdle()
    }

    @Test
    fun theSoundsAreOneTapAwayAndOneTapBack() {
        for (fontScale in listOf(1f, 1.3f, 2f)) runSmallPhoneUiTest(fontScale) {
            val services = openStart()
            onNode(hasText("Start listening") and hasClickAction()).assertIsDisplayed()
            val sounds = onNode(hasText("Sounds to report: birds") and hasClickAction()).performScrollTo().assertIsDisplayed()
            val spoken = sounds.fetchSemanticsNode().config
            assertEquals(Role.Button, spoken[SemanticsProperties.Role])
            assertEquals("change the sounds", spoken[SemanticsActions.OnClick].label)
            assertNothingCutOffAndEveryTargetLargeEnough()

            sounds.performClick()
            waitForIdle()
            if (fontScale < 2f) FieldReportableSoundCategory.entries.forEach { onNodeWithTag(FieldSettingsTestTags.soundCategorySwitch(it)).assertIsDisplayed() }
            switchDrones()
            assertEquals(setOf(FieldReportableSoundCategory.BIRDS, FieldReportableSoundCategory.DRONE), services.settingsStore.settings.value.session.reportableSoundCategories.toSet())
            assertNothingCutOffAndEveryTargetLargeEnough()

            onNode(hasContentDescriptionExactly("Back")).performClick()
            waitForIdle()
            onNodeWithTag(StartFlowTestTags.START_SCREEN).assertIsDisplayed()
            onNode(hasText("Sounds to report: birds and drones") and hasClickAction()).assertExists()
        }
    }

    @Test
    fun aChosenSoundWhoseModelIsMissingIsSaidNotToBeReady() = runSmallPhoneUiTest(fontScale = 1.3f) {
        openStart(yamnet = FieldModelFileState.Missing)
        onNode(hasText("Sounds to report: birds") and hasClickAction()).performScrollTo().performClick()
        waitForIdle()
        switchDrones()
        onNode(hasContentDescriptionExactly("Back")).performClick()
        waitForIdle()
        onNode(hasText("Sounds to report: birds. Not ready: drones") and hasClickAction()).assertExists()
        assertNothingCutOffAndEveryTargetLargeEnough()
    }
}
