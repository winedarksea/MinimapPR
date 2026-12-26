@file:OptIn(ExperimentalTestApi::class)

package com.minimappr.field.ui.start

import androidx.compose.ui.semantics.ProgressBarRangeInfo
import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertRangeInfoEquals
import androidx.compose.ui.test.assertTextContains
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import com.minimappr.field.models.FieldModelCatalog
import com.minimappr.field.models.FieldModelFileState
import com.minimappr.field.session.entry.SessionEntryRequest
import com.minimappr.field.ui.FieldAppServices
import com.minimappr.field.ui.live.assertNothingCutOffAndEveryTargetLargeEnough
import com.minimappr.field.ui.live.runSmallPhoneUiTest
import com.minimappr.field.ui.settings.FakeFieldModelStore
import com.minimappr.field.ui.start.StartModelFixtures.memberState
import com.minimappr.field.ui.start.StartModelFixtures.ready
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** The Start screen as drawn on a small phone. */
class StartScreenUiTest {
    private val coordinator = FakeSessionEntryCoordinator()
    private val models = FakeFieldModelStore()

    private fun ComposeUiTest.showStart(birdModel: FieldModelFileState) {
        setBirdModel(birdModel)
        val services = startFlowTestServices(coordinator, relayUrl = null).run {
            FieldAppServices(sessionEntry, settingsStore, models, settingsValidator, classifierChainEditor, appVersionText)
        }
        StartFlowUiHarness(this, services)
        waitForIdle()
    }

    private fun setBirdModel(state: FieldModelFileState) {
        models.mutableMembers.value = listOf(memberState(FieldModelCatalog.birdnet, state))
    }

    @Test
    fun listenIsTheLargeChoiceAndNamesTheSound() = runSmallPhoneUiTest {
        showStart(ready)
        val listen = onNodeWithTag(StartFlowTestTags.START_SOLO).assertIsDisplayed().assertTextContains("Listen for birds").fetchSemanticsNode()
        for (tag in listOf(StartFlowTestTags.START_JOIN, StartFlowTestTags.START_HOST)) {
            val smaller = onNodeWithTag(tag).fetchSemanticsNode()
            assertTrue(smaller.boundsInRoot.top >= listen.boundsInRoot.bottom, "$tag is below Listen")
            assertTrue(smaller.size.height < listen.size.height, "$tag is smaller than Listen")
        }
        onNodeWithTag(StartFlowTestTags.START_BANNER).assertDoesNotExist()
        onNodeWithTag(StartFlowTestTags.START_SOLO).performClick()
        assertEquals(listOf<SessionEntryRequest>(SessionEntryRequest.Solo), coordinator.startedRequests)
    }

    @Test
    fun withoutAModelTheDownloadIsOfferedWithProgressErrorAndRetry() = runSmallPhoneUiTest {
        showStart(FieldModelFileState.Missing)
        onNodeWithTag(StartFlowTestTags.START_BANNER_ACTION).performScrollTo().assertTextContains("Download").performClick()
        assertEquals(listOf("download:birdnet"), models.calls)

        setBirdModel(FieldModelFileState.Downloading(20, 80))
        waitForIdle()
        onNodeWithTag(StartFlowTestTags.START_BANNER_PROGRESS).assertRangeInfoEquals(ProgressBarRangeInfo(0.25f, 0f..1f))
        onNodeWithTag(StartFlowTestTags.START_BANNER_ACTION).assertDoesNotExist()

        setBirdModel(FieldModelFileState.Failed("no space left"))
        waitForIdle()
        onNodeWithTag(StartFlowTestTags.START_BANNER_PROGRESS).assertDoesNotExist()
        onNodeWithTag(StartFlowTestTags.START_BANNER_ACTION).performScrollTo().assertTextContains("Retry").performClick()
        assertEquals(2, models.calls.size)

        setBirdModel(ready)
        waitForIdle()
        onNodeWithTag(StartFlowTestTags.START_SOLO).assertTextContains("Listen for birds")
    }

    @Test
    fun listeningWithoutNamesStaysPossible() = runSmallPhoneUiTest {
        showStart(FieldModelFileState.Missing)
        onNodeWithTag(StartFlowTestTags.START_SOLO).performScrollTo().assertTextContains("Listen without names").performClick()
        assertEquals(listOf<SessionEntryRequest>(SessionEntryRequest.Solo), coordinator.startedRequests)
    }

    @Test
    fun everyChoiceIsReachableAndWholeWithLargeText() {
        for (fontScale in listOf(1f, 1.5f)) {
            for (state in listOf(ready, FieldModelFileState.Missing, FieldModelFileState.Downloading(20, 80), FieldModelFileState.Failed("no space left"))) {
                runSmallPhoneUiTest(fontScale) {
                    showStart(state)
                    for (tag in listOf(StartFlowTestTags.START_SOLO, StartFlowTestTags.START_HOST, StartFlowTestTags.START_JOIN)) {
                        onNodeWithTag(tag).performScrollTo().assertIsDisplayed()
                    }
                    assertNothingCutOffAndEveryTargetLargeEnough()
                }
            }
        }
    }
}
