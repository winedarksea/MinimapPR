@file:OptIn(ExperimentalTestApi::class)

package com.minimappr.field.ui.start

import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextReplacement
import com.minimappr.field.ui.live.runSmallPhoneUiTest
import com.minimappr.field.ui.settings.FieldSettingsTestTags
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

private const val RELAY = "https://relay.example"

/** The field still has the focus: Back is the first thing that can save it. */
class SettingsBackSavesUiTest {
    private val services = startFlowTestServices(FakeSessionEntryCoordinator(), relayUrl = null)

    private fun ComposeUiTest.typeRelayAddress(address: String): StartFlowUiHarness {
        val harness = StartFlowUiHarness(this, services)
        onNodeWithTag(StartFlowTestTags.START_SETTINGS).performClick()
        onNodeWithTag(FieldSettingsTestTags.CONNECTION_ADVANCED_TOGGLE).performScrollTo().performClick()
        onNodeWithTag(FieldSettingsTestTags.RELAY_ADDRESS_FIELD).performScrollTo().performClick().performTextReplacement(address)
        waitForIdle()
        return harness
    }

    private fun savedRelay() = services.settingsStore.settings.value.device.relayUrl

    @Test
    fun theArrowSavesARelayAddressAndLeaves() = runSmallPhoneUiTest {
        typeRelayAddress(RELAY)
        onNodeWithTag(FieldSettingsTestTags.BACK).performClick()
        onNodeWithTag(StartFlowTestTags.START_SETTINGS).assertIsDisplayed()
        assertEquals(RELAY, savedRelay())
    }

    @Test
    fun thePhonesOwnBackSavesItToo() = runSmallPhoneUiTest {
        typeRelayAddress(RELAY).systemBack()
        onNodeWithTag(StartFlowTestTags.START_SETTINGS).assertIsDisplayed()
        assertEquals(RELAY, savedRelay())
    }

    @Test
    fun openingADeveloperToolSavesItOrSaysWhyNotAsBackDoes() = runSmallPhoneUiTest {
        typeRelayAddress("relay")
        onNodeWithTag(FieldSettingsTestTags.DEVELOPER_CHIRP_LAB).performScrollTo().performClick()
        onNodeWithTag(FieldSettingsTestTags.NOT_SAVED_ON_LEAVING).assertIsDisplayed()
        onNodeWithTag(FieldSettingsTestTags.RELAY_ADDRESS_FIELD).performScrollTo().performClick().performTextReplacement(RELAY)
        onNodeWithTag(FieldSettingsTestTags.DEVELOPER_SYNC_STATUS).performScrollTo().performClick()
        onNodeWithTag(StartFlowTestTags.DEVELOPER_TOOLS_SCREEN).assertIsDisplayed()
        assertEquals(RELAY, savedRelay())
    }

    @Test
    fun aRefusedAddressKeepsSettingsOpenWithTheReasonInViewUntilTheSecondBack() = runSmallPhoneUiTest {
        val harness = typeRelayAddress("relay")
        harness.systemBack()
        onNodeWithTag(FieldSettingsTestTags.NOT_SAVED_ON_LEAVING).assertIsDisplayed()
        harness.systemBack()
        onNodeWithTag(StartFlowTestTags.START_SETTINGS).assertIsDisplayed()
        assertNull(savedRelay())
    }
}
