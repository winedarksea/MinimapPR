@file:OptIn(ExperimentalTestApi::class)

package com.minimappr.field.ui.heard

import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertTextContains
import androidx.compose.ui.test.assertTextEquals
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollToIndex
import com.minimappr.field.classify.FieldRegionalMark
import com.minimappr.field.heard.HeardCall
import com.minimappr.field.heard.HeardSession
import com.minimappr.field.heard.HeardSessionKeeper
import com.minimappr.field.node.FieldCaptureServiceState
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.ui.live.LiveScreenTestTags
import com.minimappr.field.ui.live.LiveScreenUiFixtures
import com.minimappr.field.ui.live.assertNothingCutOffAndEveryTargetLargeEnough
import com.minimappr.field.ui.live.runSmallPhoneUiTest
import com.minimappr.field.ui.start.FakeSessionEntryCoordinator
import com.minimappr.field.ui.start.StartFlowTestTags
import com.minimappr.field.ui.start.StartFlowUiHarness
import com.minimappr.field.ui.start.startFlowTestServices
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

/** The list a run leaves behind. */
class HeardSessionUiTest {
    private val keeper = HeardSessionKeeper()

    private fun ComposeUiTest.openApp(): StartFlowUiHarness =
        StartFlowUiHarness(this, startFlowTestServices(FakeSessionEntryCoordinator(), relayUrl = null, heardSessions = keeper)).also { waitForIdle() }

    private fun heard(callCount: Int, leftOut: Int = 0) = HeardSession(
        startedAtUnixMs = 0L,
        endedAtUnixMs = 7_200_000L,
        calls = (callCount downTo 1).map { HeardCall(if (it % 2 == 0) "House Wren" else "American Robin", it * 60_000L, "heard near this phone", when (it) { 1 -> FieldRegionalMark.UNUSUAL; 2 -> FieldRegionalMark.UNCERTAIN; else -> FieldRegionalMark.NONE }) },
        leftOutCallCount = leftOut,
    )

    private fun ComposeUiTest.spoken(index: Int): String {
        // The summary is item 0.
        onNodeWithTag(HeardSessionTestTags.LIST).performScrollToIndex(index + 1)
        return onNodeWithTag(HeardSessionTestTags.call(index)).fetchSemanticsNode().config[SemanticsProperties.ContentDescription].joinToString()
    }

    @Test
    fun everyCallIsListedAfterStopAndBackLeadsToStart() = runSmallPhoneUiTest {
        val harness = openApp()
        harness.serviceStatus = LiveScreenUiFixtures.solo(LiveScreenUiFixtures.soloPicture)
        waitForIdle()
        onNodeWithTag(LiveScreenTestTags.SCREEN).assertIsDisplayed()

        keeper.onRunEnded(heard(callCount = 75))
        waitForIdle()
        onNodeWithTag(LiveScreenTestTags.SCREEN).assertIsDisplayed()
        harness.serviceStatus = FieldServiceStatus(serviceState = FieldCaptureServiceState.STOPPED)
        waitForIdle()
        onNodeWithTag(HeardSessionTestTags.SCREEN).assertIsDisplayed()
        onNodeWithTag(HeardSessionTestTags.SUMMARY).assertTextEquals("75 calls")
        assertEquals("American Robin, 01:15 UTC, heard near this phone", spoken(0))
        assertEquals("American Robin, 00:01 UTC, heard near this phone, Unusual here: check before trusting", spoken(74))
        assertEquals("House Wren, 00:02 UTC, heard near this phone, Uncertain: low score, and rare here at this time of year", spoken(73))
        harness.rotate()
        onNodeWithTag(HeardSessionTestTags.BACK).assertIsDisplayed().performClick()
        waitForIdle()
        onNodeWithTag(StartFlowTestTags.START_SCREEN).assertIsDisplayed()
        assertNull(keeper.unread.value)
    }

    @Test
    fun aListLeftByAStopFromTheNotificationShowsWhenTheAppOpens() = runSmallPhoneUiTest {
        keeper.onRunEnded(heard(callCount = 1))
        openApp()
        onNodeWithTag(HeardSessionTestTags.SUMMARY).assertTextEquals("1 call")
    }

    @Test
    fun nothingHeardSaysSo() = runSmallPhoneUiTest {
        keeper.onRunEnded(heard(callCount = 0))
        openApp()
        onNodeWithTag(HeardSessionTestTags.EMPTY).assertIsDisplayed()
        onNodeWithText("No sounds named").assertExists()
        onNodeWithText("None of the chosen sounds was recognized in this session.").assertExists()
    }

    @Test
    fun aReachedLimitIsStated() = runSmallPhoneUiTest {
        keeper.onRunEnded(heard(callCount = 20, leftOut = 5))
        openApp()
        onNodeWithTag(HeardSessionTestTags.SUMMARY)
            .assertTextContains("20 of 25 calls are listed. The list was full, so uncertain calls were left out first, then the oldest.")
    }

    @Test
    fun withADroneOrGunshotAmongThemTheyAreSounds() = runSmallPhoneUiTest {
        keeper.onRunEnded(heard(callCount = 20, leftOut = 5).copy(countsOtherSoundsThanBirds = true))
        openApp()
        onNodeWithTag(HeardSessionTestTags.SUMMARY)
            .assertTextContains("20 of 25 sounds are listed. The list was full, so uncertain sounds were left out first, then the oldest.")
    }

    @Test
    fun itIsWholeWithLargeText() = runSmallPhoneUiTest(fontScale = 1.5f) {
        keeper.onRunEnded(heard(callCount = 20, leftOut = 5))
        openApp()
        onNodeWithTag(HeardSessionTestTags.BACK).assertIsDisplayed()
        assertNothingCutOffAndEveryTargetLargeEnough()
    }
}
