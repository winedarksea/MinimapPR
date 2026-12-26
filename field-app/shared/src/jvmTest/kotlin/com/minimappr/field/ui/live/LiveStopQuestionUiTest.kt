@file:OptIn(ExperimentalTestApi::class)

package com.minimappr.field.ui.live

import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.ui.start.FakeSessionEntryCoordinator
import com.minimappr.field.ui.start.StartFlowUiHarness
import com.minimappr.field.ui.start.startFlowTestServices
import kotlin.test.Test
import kotlin.test.assertEquals

/** Stop asks only when it takes the session away from somebody. */
class LiveStopQuestionUiTest {
    private val coordinator = FakeSessionEntryCoordinator(SessionEntryState.HostingWifi(emptyList(), memberCount = 3))

    private fun ComposeUiTest.pressStop(status: FieldServiceStatus): StartFlowUiHarness {
        val harness = StartFlowUiHarness(this, startFlowTestServices(coordinator, relayUrl = null))
        harness.serviceStatus = status
        waitForIdle()
        onNodeWithTag(LiveScreenTestTags.STOP).performClick()
        waitForIdle()
        return harness
    }

    @Test
    fun aHostWithAConnectedPhoneIsToldTheEffectAndCanGoOn() = runSmallPhoneUiTest {
        val harness = pressStop(LiveScreenUiFixtures.session(LiveScreenUiFixtures.located, connectedPeerCount = 1))
        assertEquals(0, coordinator.cancelCount)
        onNodeWithText("the other phone loses its connection", substring = true).assertIsDisplayed()
        harness.rotate()
        onNodeWithTag(LiveScreenTestTags.STOP_CANCEL).performClick()
        onNodeWithTag(LiveScreenTestTags.STOP_QUESTION).assertDoesNotExist()
        assertEquals(0, coordinator.cancelCount)
        onNodeWithTag(LiveScreenTestTags.HEADLINE).assertIsDisplayed()

        onNodeWithTag(LiveScreenTestTags.STOP).performClick()
        onNodeWithTag(LiveScreenTestTags.STOP_CONFIRM).performClick()
        assertEquals(1, coordinator.cancelCount)
    }

    @Test
    fun aHostWhosePhonesHaveLeftIsNotAsked() = runSmallPhoneUiTest {
        // The picture still lists three members.
        pressStop(LiveScreenUiFixtures.session(LiveScreenUiFixtures.located, connectedPeerCount = 0))
        assertEquals(1, coordinator.cancelCount)
    }

    @Test
    fun aJoinedPhoneIsNotAsked() = runSmallPhoneUiTest {
        pressStop(LiveScreenUiFixtures.session(LiveScreenUiFixtures.located, connectedPeerCount = 1, isHost = false))
        assertEquals(1, coordinator.cancelCount)
    }

    @Test
    fun soloListeningIsNotAsked() = runSmallPhoneUiTest {
        pressStop(LiveScreenUiFixtures.solo(LiveScreenUiFixtures.soloPicture))
        assertEquals(1, coordinator.cancelCount)
    }

    @Test
    fun theQuestionIsWholeWithLargeText() = runSmallPhoneUiTest(fontScale = 1.5f) {
        pressStop(LiveScreenUiFixtures.session(LiveScreenUiFixtures.located, connectedPeerCount = 2))
        for (tag in listOf(LiveScreenTestTags.STOP_CONFIRM, LiveScreenTestTags.STOP_CANCEL)) onNodeWithTag(tag).assertIsDisplayed()
        assertNothingCutOffAndEveryTargetLargeEnough()
    }
}
