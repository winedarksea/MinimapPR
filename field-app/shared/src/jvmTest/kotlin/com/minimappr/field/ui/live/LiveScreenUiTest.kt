@file:OptIn(ExperimentalTestApi::class)

package com.minimappr.field.ui.live

import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsNotDisplayed
import androidx.compose.ui.test.assertTextContains
import androidx.compose.ui.test.assertTextEquals
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.ui.live.LiveTestPictures.node
import com.minimappr.field.ui.live.LiveTestPictures.partnerId
import com.minimappr.field.ui.live.LiveTestPictures.picture
import com.minimappr.field.ui.live.LiveTestPictures.robinId
import com.minimappr.field.ui.live.LiveTestPictures.selfId
import com.minimappr.field.ui.live.LiveTestPictures.thirdId
import com.minimappr.field.ui.live.LiveTestPictures.wrenId
import com.minimappr.field.ui.start.FakeSessionEntryCoordinator
import com.minimappr.field.ui.start.StartFlowUiHarness
import com.minimappr.field.ui.start.startFlowTestServices
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** The Live screen as drawn on a small phone. */
class LiveScreenUiTest {
    private val robinRow = LiveScreenTestTags.speciesCard(LiveSoundKey.Species(robinId))
    private val wrenRow = LiveScreenTestTags.speciesCard(LiveSoundKey.Species(wrenId))
    private val coordinator = FakeSessionEntryCoordinator()

    private fun ComposeUiTest.showLive(status: FieldServiceStatus, entryState: SessionEntryState = SessionEntryState.Idle): StartFlowUiHarness {
        coordinator.state.value = entryState
        val harness = StartFlowUiHarness(this, startFlowTestServices(coordinator, relayUrl = null))
        harness.serviceStatus = status
        waitForIdle()
        return harness
    }

    private fun ComposeUiTest.spoken(tag: String): String =
        onNodeWithTag(tag).fetchSemanticsNode().config[SemanticsProperties.ContentDescription].joinToString()

    @Test
    fun theBarStaysWhileTheListScrolls() = runSmallPhoneUiTest {
        showLive(LiveScreenUiFixtures.session(LiveScreenUiFixtures.longList, connectedPeerCount = 0))
        onNodeWithTag(LiveScreenTestTags.speciesCard(LiveSoundKey.Species(LiveScreenUiFixtures.OLDEST_LABEL_ID))).performScrollTo()
        onNodeWithTag(LiveScreenTestTags.HEADLINE).assertIsNotDisplayed()
        for (tag in listOf(LiveScreenTestTags.HEADER_TITLE, LiveScreenTestTags.PHONE_COUNT, LiveScreenTestTags.STOP)) onNodeWithTag(tag).assertIsDisplayed()
        onNodeWithTag(LiveScreenTestTags.STOP).performClick()
        assertEquals(1, coordinator.cancelCount)
    }

    @Test
    fun theCountIsTheConnectedPhonesNotEveryPhoneEverSeen() = runSmallPhoneUiTest {
        val seenThree = picture(emptyList(), emptyList(), nodes = listOf(node(selfId, true, null), node(partnerId, false, null), node(thirdId, false, null)))
        val harness = showLive(LiveScreenUiFixtures.session(seenThree, connectedPeerCount = 1))
        onNodeWithTag(LiveScreenTestTags.PHONE_COUNT).assertTextEquals("1 phone connected")
        harness.serviceStatus = LiveScreenUiFixtures.session(seenThree, connectedPeerCount = 2)
        waitForIdle()
        onNodeWithTag(LiveScreenTestTags.PHONE_COUNT).assertTextEquals("2 phones connected")
        harness.serviceStatus = LiveScreenUiFixtures.session(seenThree, connectedPeerCount = 0)
        waitForIdle()
        onNodeWithTag(LiveScreenTestTags.PHONE_COUNT).assertTextEquals("No phones connected")
        harness.serviceStatus = LiveScreenUiFixtures.solo(LiveScreenUiFixtures.soloPicture)
        waitForIdle()
        onNodeWithTag(LiveScreenTestTags.PHONE_COUNT).assertTextEquals("Solo")
        onNodeWithTag(LiveScreenTestTags.HEADER_TITLE).assertTextEquals("Listening")
    }

    @Test
    fun theNewestCallIsOnTopAndScoresAreOnlyInTheDetail() = runSmallPhoneUiTest {
        showLive(LiveScreenUiFixtures.session(LiveScreenUiFixtures.heardOnly))
        onNodeWithTag(LiveScreenTestTags.HEADLINE).assertIsDisplayed()
        assertTrue(spoken(LiveScreenTestTags.HEADLINE).contains("House Wren"))
        val headlineTop = onNodeWithTag(LiveScreenTestTags.HEADLINE).fetchSemanticsNode().boundsInRoot.top
        assertTrue(headlineTop < onNodeWithTag(LiveScreenTestTags.STATUS_LINE).fetchSemanticsNode().boundsInRoot.top)
        onNodeWithText("Recent calls").assertExists()
        for (score in listOf("0.92", "0.61")) onNodeWithText(score, substring = true, useUnmergedTree = true).assertDoesNotExist()

        onNodeWithTag(robinRow).performScrollTo().performClick()
        onNodeWithText("0.92", substring = true, useUnmergedTree = true).assertExists()
        onNodeWithText("0.61", substring = true, useUnmergedTree = true).assertDoesNotExist()
        onNodeWithTag(robinRow).performScrollTo().performClick()
        onNodeWithText("0.92", substring = true, useUnmergedTree = true).assertDoesNotExist()
    }

    @Test
    fun anUncertainBirdIsMarkedInWordsAndIsNotTheHeadlineBesideASurerOne() = runSmallPhoneUiTest {
        val uncertain = "Uncertain: low score, and rare here at this time of year"
        val harness = showLive(LiveScreenUiFixtures.uncertainWrenAfterARobin)
        assertTrue(spoken(LiveScreenTestTags.HEADLINE).startsWith("American Robin"), spoken(LiveScreenTestTags.HEADLINE))
        assertEquals("House Wren, 5\u00A0s ago, heard by SM-A037F, $uncertain", spoken(wrenRow))
        val mark = LiveScreenTestTags.regionalMark(LiveSoundKey.Species(wrenId))
        onNodeWithTag(mark, useUnmergedTree = true).assertTextEquals(uncertain)
        onNodeWithTag(wrenRow).performScrollTo().performClick()
        onNodeWithTag(mark, useUnmergedTree = true).assertTextEquals(uncertain)
        assertTrue(spoken(wrenRow).endsWith("Score 0.61, $uncertain"), spoken(wrenRow))
        assertNothingCutOffAndEveryTargetLargeEnough()

        harness.serviceStatus = LiveScreenUiFixtures.uncertainWrenOnly
        waitForIdle()
        assertEquals("House Wren, 5\u00A0s ago, heard by SM-A037F, $uncertain", spoken(LiveScreenTestTags.HEADLINE))
    }

    @Test
    fun theJoinCodeIsBehindInvite() = runSmallPhoneUiTest {
        val harness = showLive(LiveScreenUiFixtures.session(LiveScreenUiFixtures.heardOnly, connectedPeerCount = 0), LiveScreenUiFixtures.hostingCellular)
        onNodeWithTag(LiveScreenTestTags.INVITE_CODE).assertDoesNotExist()
        onNodeWithTag(LiveScreenTestTags.INVITE_TOGGLE).performClick()
        onNodeWithTag(LiveScreenTestTags.INVITE_CODE).performScrollTo().assertIsDisplayed()
        harness.rotate()
        onNodeWithTag(LiveScreenTestTags.INVITE_CODE).assertExists()
        onNodeWithTag(LiveScreenTestTags.INVITE_TOGGLE).performClick()
        onNodeWithTag(LiveScreenTestTags.INVITE_CODE).assertDoesNotExist()
    }

    @Test
    fun theWifiInvitationHasNoCodeAndLeavesOnceAPhoneIsConnected() = runSmallPhoneUiTest {
        val harness = showLive(LiveScreenUiFixtures.session(LiveScreenUiFixtures.heardOnly, connectedPeerCount = 0), LiveScreenUiFixtures.hostingWifi)
        onNodeWithTag(LiveScreenTestTags.INVITE_WIFI_TEXT).assertExists()
        harness.serviceStatus = LiveScreenUiFixtures.session(LiveScreenUiFixtures.heardOnly, connectedPeerCount = 1)
        waitForIdle()
        onNodeWithTag(LiveScreenTestTags.INVITE_WIFI_TEXT).assertDoesNotExist()
        onNodeWithTag(LiveScreenTestTags.INVITE_TOGGLE).performClick()
        onNodeWithTag(LiveScreenTestTags.INVITE_WIFI_TEXT).assertExists()
    }

    @Test
    fun onlyAHostIsOfferedInvite() = runSmallPhoneUiTest {
        showLive(LiveScreenUiFixtures.solo(LiveScreenUiFixtures.soloPicture))
        onNodeWithTag(LiveScreenTestTags.INVITE_TOGGLE).assertDoesNotExist()
    }

    @Test
    fun theMapWaitsForAPositionOrDirection() = runSmallPhoneUiTest {
        val harness = showLive(LiveScreenUiFixtures.session(LiveScreenUiFixtures.heardOnly))
        onNodeWithTag(LiveScreenTestTags.SCENE).assertDoesNotExist()
        onNodeWithTag(LiveScreenTestTags.LOCATION_PENDING).assertExists()
        for (picture in listOf(LiveScreenUiFixtures.pairBearing, LiveScreenUiFixtures.located)) {
            harness.serviceStatus = LiveScreenUiFixtures.session(picture)
            waitForIdle()
            onNodeWithTag(LiveScreenTestTags.SCENE).assertExists()
            onNodeWithTag(LiveScreenTestTags.LOCATION_PENDING).assertDoesNotExist()
            onNodeWithText("Relative to phones").assertExists()
            onNodeWithText("up is not north", substring = true).assertExists()
        }
    }

    @Test
    fun aBearingThatFitsBothSidesSaysSoInWordsAndUnderTheMap() = runSmallPhoneUiTest {
        showLive(LiveScreenUiFixtures.session(LiveScreenUiFixtures.pairBearing))
        for (tag in listOf(LiveScreenTestTags.HEADLINE, robinRow)) assertTrue("left or right of the line" in spoken(tag), spoken(tag))
        onNodeWithTag(LiveScreenTestTags.SCENE_HINTS).assertTextContains(LiveUserFacingText.MIRRORED_DIRECTION_HINT, substring = true)
    }

    @Test
    fun aScreenReaderHearsNameAgeAndLocation() = runSmallPhoneUiTest {
        val harness = showLive(LiveScreenUiFixtures.session(LiveScreenUiFixtures.located))
        val expectations = mapOf(
            LiveScreenTestTags.HEADLINE to listOf("American Robin", "2\u00A0s ago", "m from"),
            robinRow to listOf("American Robin", "2\u00A0s ago", "m from"),
            wrenRow to listOf("House Wren", "5\u00A0s ago", "heard by SM-A037F"),
        )
        expectations.forEach { (tag, parts) -> parts.forEach { part -> assertTrue(part in spoken(tag), "$tag says: ${spoken(tag)}") } }

        harness.serviceStatus = LiveScreenUiFixtures.solo(LiveScreenUiFixtures.soloPicture.copy(sessionTimeNs = null))
        waitForIdle()
        assertTrue("received, time unknown" in spoken(LiveScreenTestTags.HEADLINE), spoken(LiveScreenTestTags.HEADLINE))
        assertTrue("time unknown" in spoken(robinRow), spoken(robinRow))
    }

    @Test
    fun aBirdHeardAgainIsNotSpokenOrShownWhereItWas() = runSmallPhoneUiTest {
        showLive(LiveScreenUiFixtures.session(LiveScreenUiFixtures.placedEarlier))
        assertEquals("American Robin, 2\u00A0s ago, heard by SM-A037F, last placed 1\u00A0min ago, about 4.5\u00A0m from Pixel 3a, toward this phone", spoken(LiveScreenTestTags.HEADLINE))
        assertEquals("American Robin, 2\u00A0s ago, heard by SM-A037F", spoken(robinRow))
        onNodeWithTag(robinRow).performScrollTo().performClick()
        assertTrue("heard by SM-A037F · 2\u00A0s ago, last placed 1\u00A0min ago, about 4.5\u00A0m" in spoken(robinRow), spoken(robinRow))
    }

    @Test
    fun invitePutsTheCodeOnScreenHoweverLittleRoomThereIs() {
        for ((fontScale, landscape) in listOf(1f to false, 2f to false, 1f to true, 2f to true)) runSmallPhoneUiTest(fontScale, landscape) {
            showLive(LiveScreenUiFixtures.session(LiveScreenUiFixtures.located), LiveScreenUiFixtures.hostingCellular)
            onNodeWithTag(LiveScreenTestTags.INVITE_TOGGLE).performScrollTo().performClick()
            waitForIdle()
            assertWhollyOnScreen(LiveScreenTestTags.INVITE_CODE)
        }
        runSmallPhoneUiTest(fontScale = 2f, landscape = true) {
            showLive(LiveScreenUiFixtures.session(LiveScreenUiFixtures.located), LiveScreenUiFixtures.hostingWifi)
            onNodeWithTag(LiveScreenTestTags.INVITE_TOGGLE).performScrollTo().performClick()
            waitForIdle()
            assertWhollyOnScreen(LiveScreenTestTags.INVITE_WIFI_TEXT)
        }
    }

    @Test
    fun nothingIsCutOffOnASmallPhoneWithLargeText() {
        for (fontScale in listOf(1f, 1.5f)) {
            for (picture in listOf(LiveScreenUiFixtures.heardOnly, LiveScreenUiFixtures.pairBearing, LiveScreenUiFixtures.located, LiveScreenUiFixtures.placedEarlier)) runSmallPhoneUiTest(fontScale) {
                showLive(LiveScreenUiFixtures.session(picture), LiveScreenUiFixtures.hostingCellular)
                onNodeWithTag(LiveScreenTestTags.STOP).assertIsDisplayed()
                onNodeWithTag(LiveScreenTestTags.INVITE_TOGGLE).performClick()
                onNodeWithTag(robinRow).performScrollTo().performClick()
                onNodeWithTag(LiveScreenTestTags.DETAILS_TOGGLE).performScrollTo().performClick()
                assertNothingCutOffAndEveryTargetLargeEnough()
            }
        }
    }

    /** What the device tests do with these tags: scroll to them, although the bar itself never moves. */
    @Test
    fun theDeviceTestsCanScrollToTheBarsButtons() = runSmallPhoneUiTest(fontScale = 2f) {
        showLive(FieldServiceStatus(), LiveScreenUiFixtures.hostingWifi)
        onNodeWithTag(LiveScreenTestTags.HEADER_TITLE).assertIsDisplayed()
        for (tag in listOf(LiveScreenTestTags.STOP, LiveScreenTestTags.SETTINGS)) onNodeWithTag(tag).performScrollTo().assertIsDisplayed()
        onNodeWithTag(LiveScreenTestTags.INVITE_WIFI_TEXT).performScrollTo().assertExists()
    }
}
