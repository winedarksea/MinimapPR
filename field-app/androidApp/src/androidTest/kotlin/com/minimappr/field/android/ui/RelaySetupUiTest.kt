package com.minimappr.field.android.ui

import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertTextContains
import androidx.compose.ui.test.junit4.StateRestorationTester
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextInput
import androidx.test.ext.junit.runners.AndroidJUnit4
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.ui.FieldApp
import com.minimappr.field.ui.FieldAppActions
import com.minimappr.field.ui.start.StartFlowTestTags
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

/** Join by code without a relay: setup is offered first, and the typed code survives it and a recreation. */
@RunWith(AndroidJUnit4::class)
class RelaySetupUiTest {
    @get:Rule
    val composeRule = createComposeRule()

    private val relayAddress = "https://relay.example.org"
    private val settleTimeoutMilliseconds = 5_000L

    @Test
    fun aTypedCodeSurvivesRelaySetupAndRecreation() {
        val (services, settingsStore) = fieldAppUiTestServices(FakeSessionEntryCoordinator())
        val restoration = StateRestorationTester(composeRule)
        restoration.setContent {
            FieldApp(FieldServiceStatus(), ffiSurfaceVersion = 0, discoveredHosts = emptyList(), actions = FieldAppActions(), services = services)
        }
        composeRule.onNodeWithTag(StartFlowTestTags.START_JOIN).performScrollTo().performClick()
        composeRule.onNodeWithTag(StartFlowTestTags.JOIN_CODE_INPUT).performScrollTo().performTextInput("k7qx731904")
        restoration.emulateSavedInstanceStateRestore()

        composeRule.onNodeWithTag(StartFlowTestTags.JOIN_RELAY_SETUP).performScrollTo().performClick()
        composeRule.onNodeWithTag(StartFlowTestTags.RELAY_SETUP_ADDRESS).performScrollTo().performTextInput(relayAddress)
        composeRule.onNodeWithTag(StartFlowTestTags.RELAY_SETUP_SAVE).performScrollTo().performClick()

        composeRule.waitUntil(settleTimeoutMilliseconds) { settingsStore.settings.value.device.relayUrl != null }
        assertEquals(relayAddress, settingsStore.settings.value.device.relayUrl)
        composeRule.onNodeWithTag(StartFlowTestTags.JOIN_SCREEN).assertIsDisplayed()
        composeRule.onNodeWithTag(StartFlowTestTags.JOIN_CODE_INPUT).assertTextContains("K7QX-731904")
    }
}
