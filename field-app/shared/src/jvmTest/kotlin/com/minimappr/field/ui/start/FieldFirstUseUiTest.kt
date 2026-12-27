@file:OptIn(ExperimentalTestApi::class)

package com.minimappr.field.ui.start

import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.assertTextContains
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.runComposeUiTest
import com.minimappr.field.node.FieldCaptureServiceState
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.permissions.FakeFieldPermissionPlatform
import com.minimappr.field.permissions.FieldPermissionFlow
import com.minimappr.field.permissions.FieldPermissionStanding
import com.minimappr.field.permissions.FieldRuntimePermission
import com.minimappr.field.permissions.permissionsRequiredToEnter
import com.minimappr.field.session.entry.HostingBlocker
import com.minimappr.field.session.entry.HostingReadiness
import com.minimappr.field.session.entry.HostingReadinessByChoice
import com.minimappr.field.session.entry.SessionEntryPreparationStep
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.ui.FieldAppServices
import com.minimappr.field.ui.permissions.FieldPermissionCard
import com.minimappr.field.ui.permissions.FieldPermissionTestTags
import com.minimappr.field.ui.settings.FieldSettingsTestTags
import kotlin.test.Test
import kotlin.test.assertEquals

/** First use through the real screens: permission prompts and relay setup. */
class FieldFirstUseUiTest {
    private val platform = FakeFieldPermissionPlatform()
    private var starts = 0
    private val flow = FieldPermissionFlow(platform, onEntryPermitted = { starts++ })

    private fun FieldAppServices.withPermissions() = FieldAppServices(
        sessionEntry, settingsStore, modelStore, settingsValidator, classifierChainEditor, appVersionText, flow,
    )

    private fun ComposeUiTest.click(tag: String) = onNodeWithTag(tag).performScrollTo().performClick()

    private fun ComposeUiTest.showWaitingForMicrophone(coordinator: FakeSessionEntryCoordinator = FakeSessionEntryCoordinator()): StartFlowUiHarness {
        val harness = StartFlowUiHarness(this, startFlowTestServices(coordinator, relayUrl = null).withPermissions())
        flow.beginEntry(permissionsRequiredToEnter(null, attended = true), attended = true)
        waitForIdle()
        return harness
    }

    @Test
    fun theMicrophoneIsExplainedAndARefusalOffersTryAgainThenAndroidSettings() = runComposeUiTest {
        showWaitingForMicrophone()
        onNodeWithTag(FieldPermissionTestTags.ENTRY_EXPLANATION).assertIsDisplayed()
        onNodeWithTag(FieldPermissionTestTags.ENTRY_OPEN_SETTINGS).assertDoesNotExist()
        click(FieldPermissionTestTags.ENTRY_ASK)
        assertEquals(listOf(FieldRuntimePermission.MICROPHONE), platform.dialogs)

        runOnIdle { platform.refuse(flow, FieldRuntimePermission.MICROPHONE) }
        click(FieldPermissionTestTags.ENTRY_ASK)
        runOnIdle { platform.refuse(flow, FieldRuntimePermission.MICROPHONE) }
        waitForIdle()
        onNodeWithTag(FieldPermissionTestTags.ENTRY_ASK).assertDoesNotExist()
        click(FieldPermissionTestTags.ENTRY_OPEN_SETTINGS)
        assertEquals(listOf(FieldRuntimePermission.MICROPHONE), platform.settingsOpened)

        runOnIdle {
            platform.granted += FieldRuntimePermission.MICROPHONE
            flow.onReturnToApp()
        }
        waitForIdle()
        onNodeWithTag(FieldPermissionTestTags.ENTRY_SCREEN).assertDoesNotExist()
        assertEquals(1, starts)
    }

    @Test
    fun backFromTheExplanationAbandonsTheStart() = runComposeUiTest {
        val coordinator = FakeSessionEntryCoordinator()
        showWaitingForMicrophone(coordinator)
        coordinator.state.value = SessionEntryState.Preparing(SessionEntryPreparationStep.REQUESTING_PERMISSIONS)
        waitForIdle()
        onNodeWithTag(FieldPermissionTestTags.ENTRY_BACK).performClick()
        onNodeWithTag(StartFlowTestTags.START_SCREEN).assertIsDisplayed()
        assertEquals(1, coordinator.cancelCount)
        assertEquals(0, starts)
    }

    @Test
    fun optionalPermissionsAppearOneAtATimeOnlyWhileListening() = runComposeUiTest {
        platform.granted += FieldRuntimePermission.MICROPHONE
        val harness = StartFlowUiHarness(this, startFlowTestServices(FakeSessionEntryCoordinator(), relayUrl = null).withPermissions())
        val notifications = FieldPermissionTestTags.card(FieldRuntimePermission.NOTIFICATIONS)
        harness.serviceStatus = FieldServiceStatus(FieldCaptureServiceState.STARTING, FieldServiceMode.CAPTURE)
        waitForIdle()
        onNodeWithTag(notifications).assertDoesNotExist()
        harness.serviceStatus = FieldServiceStatus(FieldCaptureServiceState.RUNNING, FieldServiceMode.CAPTURE)
        waitForIdle()
        onNodeWithTag(notifications).assertExists()
        onNodeWithTag(FieldPermissionTestTags.card(FieldRuntimePermission.LOCATION)).assertDoesNotExist()

        click(FieldPermissionTestTags.cardAllow(FieldRuntimePermission.NOTIFICATIONS))
        assertEquals(listOf(FieldRuntimePermission.NOTIFICATIONS), platform.dialogs)
        runOnIdle { platform.refuse(flow, FieldRuntimePermission.NOTIFICATIONS) }
        waitForIdle()
        onNodeWithTag(notifications).assertDoesNotExist()
        onNodeWithTag(StartFlowTestTags.LIVE_CONTAINER).assertExists()

        click(FieldPermissionTestTags.cardNotNow(FieldRuntimePermission.LOCATION))
        onNodeWithTag(FieldPermissionTestTags.card(FieldRuntimePermission.LOCATION)).assertDoesNotExist()
        assertEquals(1, platform.dialogs.size)
    }

    @Test
    fun openingSettingsAsksNothingAndSwitchingUnusualBirdsOnAsksForLocation() = runComposeUiTest {
        StartFlowUiHarness(this, startFlowTestServices(FakeSessionEntryCoordinator(), relayUrl = null).withPermissions())
        onNodeWithTag(StartFlowTestTags.START_SETTINGS).performClick()
        click(FieldSettingsTestTags.FLAG_UNUSUAL_SPECIES_SWITCH) // on by default: off
        assertEquals(emptyList(), platform.dialogs)
        click(FieldSettingsTestTags.FLAG_UNUSUAL_SPECIES_SWITCH)
        waitForIdle()
        assertEquals(listOf(FieldRuntimePermission.LOCATION), platform.dialogs)
    }

    @Test
    fun joiningByCodeOffersRelaySetupFirstAndKeepsTheTypedCode() = runComposeUiTest {
        val services = startFlowTestServices(FakeSessionEntryCoordinator(), relayUrl = null)
        val harness = StartFlowUiHarness(this, services)
        click(StartFlowTestTags.START_JOIN)
        onNodeWithTag(StartFlowTestTags.JOIN_CELLULAR_NOTICE).assertExists()
        onNodeWithTag(StartFlowTestTags.JOIN_CODE_INPUT).performScrollTo().performTextInput("k7qx731904")
        onNodeWithTag(StartFlowTestTags.JOIN_CODE_SUBMIT).assertIsNotEnabled()

        click(StartFlowTestTags.JOIN_RELAY_SETUP)
        onNodeWithTag(StartFlowTestTags.RELAY_SETUP_ADDRESS).performTextInput("relay.example.org")
        harness.rotate()
        click(StartFlowTestTags.RELAY_SETUP_SAVE)
        onNodeWithTag(StartFlowTestTags.RELAY_SETUP_SCREEN).assertIsDisplayed()
        assertEquals(null, services.settingsStore.settings.value.device.relayUrl, "an address without https:// is not saved")
        onNodeWithTag(StartFlowTestTags.RELAY_SETUP_BACK).performClick()
        onNodeWithTag(StartFlowTestTags.JOIN_CODE_INPUT).assertTextContains("K7QX-731904")

        click(StartFlowTestTags.JOIN_RELAY_SETUP)
        onNodeWithTag(StartFlowTestTags.RELAY_SETUP_ADDRESS).performTextInput(TEST_RELAY_ADDRESS)
        click(StartFlowTestTags.RELAY_SETUP_SAVE)
        waitForIdle()
        assertEquals(TEST_RELAY_ADDRESS, services.settingsStore.settings.value.device.relayUrl)
        onNodeWithTag(StartFlowTestTags.JOIN_CELLULAR_NOTICE).assertDoesNotExist()
        onNodeWithTag(StartFlowTestTags.JOIN_CODE_INPUT).assertTextContains("K7QX-731904")
        onNodeWithTag(StartFlowTestTags.JOIN_CODE_SUBMIT).assertIsEnabled()
    }

    @Test
    fun savingARelayTwiceInARowReturnsToJoinOnly() = runComposeUiTest {
        StartFlowUiHarness(this, startFlowTestServices(FakeSessionEntryCoordinator(), relayUrl = null))
        click(StartFlowTestTags.START_JOIN)
        click(StartFlowTestTags.JOIN_RELAY_SETUP)
        onNodeWithTag(StartFlowTestTags.RELAY_SETUP_ADDRESS).performTextInput(TEST_RELAY_ADDRESS)
        val save = checkNotNull(onNodeWithTag(StartFlowTestTags.RELAY_SETUP_SAVE).fetchSemanticsNode().config[SemanticsActions.OnClick].action)
        // Both taps land before the first one has redrawn the screen.
        runOnIdle { repeat(2) { save() } }
        waitForIdle()
        onNodeWithTag(StartFlowTestTags.JOIN_SCREEN).assertIsDisplayed()
    }

    @Test
    fun anOptionalPermissionAndroidWillNotAskForAlwaysHasAWayToItsSettings() = runComposeUiTest {
        // Refused twice, then back from Android's settings with nothing changed.
        repeat(2) { platform.refuse(flow, FieldRuntimePermission.LOCATION) }
        flow.openSystemSettings(FieldRuntimePermission.LOCATION)
        flow.onReturnToApp()
        // A user of an older build who had refused: the first request comes back refused without a dialog.
        platform.swipeAway(flow, FieldRuntimePermission.MOTION)
        platform.settingsOpened.clear()

        StartFlowUiHarness(this, startFlowTestServices(FakeSessionEntryCoordinator(), relayUrl = null).withPermissions())
        onNodeWithTag(StartFlowTestTags.START_SETTINGS).performClick()
        for (permission in listOf(FieldRuntimePermission.LOCATION, FieldRuntimePermission.MOTION)) {
            onNodeWithTag(FieldPermissionTestTags.settingsAction(permission)).assertExists()
            click(FieldPermissionTestTags.settingsOpenSettings(permission))
        }
        assertEquals(listOf(FieldRuntimePermission.LOCATION, FieldRuntimePermission.MOTION), platform.settingsOpened)
        onNodeWithTag(FieldPermissionTestTags.settingsOpenSettings(FieldRuntimePermission.NOTIFICATIONS)).assertDoesNotExist()
    }

    @Test
    fun aRefusedPermissionCardOffersAndroidSettingsBesideAllow() = runComposeUiTest {
        var opened = 0
        setContent {
            FieldPermissionCard(
                FieldRuntimePermission.LOCAL_NETWORK, FieldPermissionStanding.REFUSED_MAYBE_FOR_GOOD,
                onAllow = {}, onNotNow = null, onOpenSystemSettings = { opened++ },
            )
        }
        onNodeWithTag(FieldPermissionTestTags.cardAllow(FieldRuntimePermission.LOCAL_NETWORK)).assertExists()
        onNodeWithTag(FieldPermissionTestTags.cardOpenSettings(FieldRuntimePermission.LOCAL_NETWORK)).performClick()
        assertEquals(1, opened)
    }

    @Test
    fun hostingOverCellularWithoutARelayOffersItsSetup() = runComposeUiTest {
        val readiness = HostingReadinessByChoice(HostingReadiness.Ready, HostingReadiness.Blocked(listOf(HostingBlocker.RELAY_NOT_CONFIGURED)))
        StartFlowUiHarness(this, startFlowTestServices(FakeSessionEntryCoordinator(initialReadiness = readiness), relayUrl = null))
        click(StartFlowTestTags.START_HOST)
        click(StartFlowTestTags.HOST_RELAY_SETUP)
        onNodeWithTag(StartFlowTestTags.RELAY_SETUP_BACK).performClick()
        onNodeWithTag(StartFlowTestTags.HOST_SCREEN).assertIsDisplayed()
    }
}
