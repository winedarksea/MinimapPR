@file:OptIn(ExperimentalTestApi::class)

package com.minimappr.field.ui.start

import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertTextContains
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.runComposeUiTest
import com.minimappr.field.session.entry.JoinTarget
import com.minimappr.field.session.entry.SessionEntryFailure
import com.minimappr.field.session.entry.SessionEntryRequest
import com.minimappr.field.session.entry.SessionEntryState
import kotlin.test.Test
import kotlin.test.assertEquals

class JoinDraftSurvivalUiTest {
    @Test
    fun aTypedCodeIsStillThereAfterRotationAndAfterAFailedJoin() = runComposeUiTest {
        val coordinator = FakeSessionEntryCoordinator()
        val harness = StartFlowUiHarness(this, startFlowTestServices(coordinator, TEST_RELAY_ADDRESS))
        onNodeWithTag(StartFlowTestTags.START_JOIN).performScrollTo().performClick()
        onNodeWithTag(StartFlowTestTags.JOIN_CODE_INPUT).performScrollTo().performTextInput("k7qx731904")
        harness.rotate()
        onNodeWithTag(StartFlowTestTags.JOIN_CODE_INPUT).assertTextContains("K7QX-731904")

        onNodeWithTag(StartFlowTestTags.JOIN_CODE_SUBMIT).performScrollTo().performClick()
        assertEquals(listOf<SessionEntryRequest>(SessionEntryRequest.Join(JoinTarget.Code("K7QX-731904"))), coordinator.startedRequests)
        coordinator.state.value = SessionEntryState.Failed(SessionEntryFailure.NoInternetConnection)
        waitForIdle()
        onNodeWithTag(StartFlowTestTags.FAILED_BACK).performScrollTo().performClick()

        onNodeWithTag(StartFlowTestTags.JOIN_CODE_INPUT).assertTextContains("K7QX-731904")
    }
}
