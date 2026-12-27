@file:OptIn(ExperimentalTestApi::class)

package com.minimappr.field.ui.start

import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.onAllNodesWithTag
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.runComposeUiTest
import com.minimappr.field.session.entry.DiscoveredSession
import com.minimappr.field.session.entry.HostingChoice
import com.minimappr.field.session.entry.JoinTarget
import com.minimappr.field.session.entry.SessionCompatibility
import com.minimappr.field.session.entry.SessionEntryFailure
import com.minimappr.field.session.entry.SessionEntryPermission
import com.minimappr.field.session.entry.SessionEntryRequest
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.session.entry.SessionTransportKind
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse

/** A turned phone, or another font size or theme, builds the activity anew: Try again must still know what to try. */
class TryAgainSurvivalUiTest {
    private val coordinator = FakeSessionEntryCoordinator()

    private fun ComposeUiTest.tryAgainRepeats(request: SessionEntryRequest, start: ComposeUiTest.() -> Unit): StartFlowUiHarness {
        val harness = StartFlowUiHarness(this, startFlowTestServices(coordinator, TEST_RELAY_ADDRESS))
        start()
        assertEquals(listOf(request), coordinator.startedRequests)
        coordinator.state.value = SessionEntryState.Failed(SessionEntryFailure.NoInternetConnection)
        waitForIdle()
        harness.rotate()
        onNodeWithTag(StartFlowTestTags.FAILED_RETRY).assertIsDisplayed().performClick()
        waitForIdle()
        assertEquals(listOf(request, request), coordinator.startedRequests)
        return harness
    }

    /** Every reason by name: a new one has to be sorted here. */
    @Test
    fun everyReasonThatCanPassIsRepeatableOnTheScreen() = runComposeUiTest {
        StartFlowUiHarness(this, startFlowTestServices(coordinator, TEST_RELAY_ADDRESS))
        tap(StartFlowTestTags.START_SOLO)
        fun offersTryAgain(reason: SessionEntryFailure): Boolean {
            coordinator.state.value = SessionEntryState.Failed(reason)
            waitForIdle()
            onNodeWithTag(StartFlowTestTags.FAILED_BACK).assertIsDisplayed()
            return onAllNodesWithTag(StartFlowTestTags.FAILED_RETRY).fetchSemanticsNodes().isNotEmpty()
        }
        val canPass = listOf(
            SessionEntryFailure.RelayUnreachable(null), SessionEntryFailure.NoInternetConnection, SessionEntryFailure.NoWifiNetwork,
            SessionEntryFailure.NoHostFound, SessionEntryFailure.HostUnreachable(null), SessionEntryFailure.NoHostAtAddress("192.0.2.7:47480", addressWasTyped = true),
            SessionEntryFailure.NoHostAtAddress("192.0.2.7:47480", addressWasTyped = false), SessionEntryFailure.AudioStartFailed(null), SessionEntryFailure.Unexpected("x"),
            SessionEntryFailure.RelayHostGaveNoAnswer,
        )
        val needsAChange = listOf(
            SessionEntryFailure.WrongJoinCode(null), SessionEntryFailure.JoinCodeMalformed, SessionEntryFailure.JoinCodeExpired, SessionEntryFailure.JoinCodeExhausted,
            SessionEntryFailure.RelayNotConfigured, SessionEntryFailure.NeedsAppUpdate, SessionEntryFailure.HostEndedSession,
        ) + SessionEntryPermission.entries.map(SessionEntryFailure::PermissionDenied)
        assertEquals(emptyList(), canPass.filterNot(::offersTryAgain))
        assertEquals(emptyList(), needsAChange.filter(::offersTryAgain))
    }

    private fun ComposeUiTest.tap(testTag: String) {
        onNodeWithTag(testTag).performScrollTo().performClick()
        waitForIdle()
    }

    @Test
    fun solo() = runComposeUiTest { tryAgainRepeats(SessionEntryRequest.Solo) { tap(StartFlowTestTags.START_SOLO) } }

    @Test
    fun host() = runComposeUiTest {
        tryAgainRepeats(SessionEntryRequest.Host(HostingChoice.Wifi)) {
            tap(StartFlowTestTags.START_HOST)
            tap(StartFlowTestTags.HOST_WIFI)
        }
    }

    @Test
    fun joinByAddress() = runComposeUiTest {
        tryAgainRepeats(SessionEntryRequest.Join(JoinTarget.Address("192.0.2.20:47480"))) {
            tap(StartFlowTestTags.START_JOIN)
            tap(StartFlowTestTags.JOIN_ADVANCED_TOGGLE)
            onNodeWithTag(StartFlowTestTags.JOIN_ADDRESS_INPUT).performScrollTo().performTextInput("192.0.2.20:47480")
            tap(StartFlowTestTags.JOIN_ADDRESS_SUBMIT)
        }
    }

    @Test
    fun joinByCodeWithTheCodeSavedNowhereButInWhatWasTyped() = runComposeUiTest {
        val harness = tryAgainRepeats(SessionEntryRequest.Join(JoinTarget.Code("K7QX-731904"))) {
            tap(StartFlowTestTags.START_JOIN)
            onNodeWithTag(StartFlowTestTags.JOIN_CODE_INPUT).performScrollTo().performTextInput("k7qx731904")
            tap(StartFlowTestTags.JOIN_CODE_SUBMIT)
        }
        // Once joined the typed code is dropped, and so must every other trace of it be.
        coordinator.state.value = SessionEntryState.Joined(SessionTransportKind.CLOUD_RELAY, "Pixel 7a")
        waitForIdle()
        assertFalse("731904" in harness.savedStateText())
    }

    @Test
    fun joinAFoundSession() = runComposeUiTest {
        val target = JoinTarget.Discovered("192.0.2.20", 47_480, "a1")
        coordinator.discoveredSessions.value = listOf(DiscoveredSession("a1", "Pixel 7a", 3, SessionCompatibility.COMPATIBLE, target))
        tryAgainRepeats(SessionEntryRequest.Join(target)) {
            tap(StartFlowTestTags.START_JOIN)
            tap(StartFlowTestTags.joinRow("a1"))
        }
    }
}
