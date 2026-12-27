@file:OptIn(ExperimentalTestApi::class)

package com.minimappr.field.ui.start

import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.semantics.ProgressBarRangeInfo
import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assert
import androidx.compose.ui.test.assertContentDescriptionEquals
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertRangeInfoEquals
import androidx.compose.ui.test.assertTextContains
import androidx.compose.ui.test.hasAnyDescendant
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performSemanticsAction
import androidx.compose.ui.text.TextLayoutResult
import com.minimappr.field.models.FieldModelCatalog
import com.minimappr.field.models.FieldModelFileState
import com.minimappr.field.session.entry.SessionEntryRequest
import com.minimappr.field.ui.FieldAppServices
import com.minimappr.field.ui.live.assertNothingCutOffAndEveryTargetLargeEnough
import com.minimappr.field.ui.live.assertWhollyOnScreen
import com.minimappr.field.ui.live.runSmallPhoneUiTest
import com.minimappr.field.ui.settings.FakeFieldModelStore
import com.minimappr.field.ui.start.StartModelFixtures.memberState
import com.minimappr.field.ui.start.StartModelFixtures.ready
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

private const val ZERO_WIDTH_SPACE = '\u200B'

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
    fun listenIsTheLargeChoiceForAnySound() = runSmallPhoneUiTest {
        showStart(ready)
        val listen = onNodeWithTag(StartFlowTestTags.START_SOLO).assertIsDisplayed().assertTextContains("Start listening").fetchSemanticsNode()
        for (tag in listOf(StartFlowTestTags.START_JOIN, StartFlowTestTags.START_HOST)) {
            val smaller = onNodeWithTag(tag).fetchSemanticsNode()
            assertTrue(smaller.boundsInRoot.top >= listen.boundsInRoot.bottom, "$tag is below Listen")
            assertTrue(smaller.size.height < listen.size.height, "$tag is smaller than Listen")
        }
        val sounds = onNodeWithTag(StartFlowTestTags.START_SOUNDS).assertIsDisplayed().assertTextContains("Sounds to report: birds").fetchSemanticsNode()
        assertTrue(sounds.boundsInRoot.top >= listen.boundsInRoot.bottom, "the sounds are under Listen")
        onNodeWithTag(StartFlowTestTags.START_BANNER).assertDoesNotExist()
        onNodeWithTag(StartFlowTestTags.START_SOLO).performClick()
        assertEquals(listOf<SessionEntryRequest>(SessionEntryRequest.Solo), coordinator.startedRequests)
    }

    @Test
    fun theSettingsGearIsRightOfTheTitleAtEveryTextSize() {
        val places = listOf(1f, 1.3f, 2f).map { fontScale ->
            lateinit var place: Rect
            runSmallPhoneUiTest(fontScale) {
                showStart(ready)
                val gear = onNodeWithTag(StartFlowTestTags.START_SETTINGS).assertIsDisplayed().assertContentDescriptionEquals("Settings").fetchSemanticsNode()
                val title = onNodeWithText("MinimapPR Field").fetchSemanticsNode()
                assertTrue(title.boundsInRoot.right <= gear.boundsInRoot.left, "beside the title at $fontScale")
                assertTrue(title.boundsInRoot.center.y in gear.boundsInRoot.top..gear.boundsInRoot.bottom, "on its line at $fontScale")
                place = gear.boundsInRoot
            }
            place
        }
        assertEquals(1, places.map { it.left }.toSet().size, "$places")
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
        onNodeWithTag(StartFlowTestTags.START_SOLO).assertTextContains("Start listening")
    }

    @Test
    fun aFailedDownloadSaysSoPlainlyAndLeavesListenOnScreen() {
        for (fontScale in listOf(1f, 1.5f)) runSmallPhoneUiTest(fontScale) {
            showStart(FieldModelFileState.Failed("connection closed after 1048576 of 80300000 bytes"))
            onNodeWithTag(StartFlowTestTags.START_BANNER).assert(hasAnyDescendant(hasText("The bird model could not be downloaded.")))
            onNodeWithTag(StartFlowTestTags.START_BANNER_DETAIL).assertDoesNotExist()
            for (tag in listOf(StartFlowTestTags.START_BANNER_ACTION, StartFlowTestTags.START_SOLO)) assertWhollyOnScreen(tag)

            onNodeWithTag(StartFlowTestTags.START_BANNER_DETAILS_TOGGLE).performClick()
            waitForIdle()
            onNodeWithTag(StartFlowTestTags.START_BANNER_DETAIL).assertTextContains("connection closed after 1048576", substring = true)
            val layouts = mutableListOf<TextLayoutResult>()
            onNodeWithTag(StartFlowTestTags.START_BANNER_DETAIL).performSemanticsAction(SemanticsActions.GetTextLayoutResult) { it(layouts) }
            val layout = layouts.single()
            val text = layout.layoutInput.text.text
            assertTrue(FieldModelCatalog.birdnet.files.first().fileName in text.replace(ZERO_WIDTH_SPACE.toString(), ""), text)
            for (line in 0 until layout.lineCount - 1) {
                val end = layout.getLineEnd(line)
                assertTrue(text[end].isWhitespace() || text[end - 1].isWhitespace() || text[end - 1] == ZERO_WIDTH_SPACE, "broken inside a word: ${text.substring(0, end).takeLast(20)}|${text.substring(end).take(20)}")
            }
            assertNothingCutOffAndEveryTargetLargeEnough()
            onNodeWithTag(StartFlowTestTags.START_BANNER_DETAILS_TOGGLE).performClick()
            onNodeWithTag(StartFlowTestTags.START_BANNER_DETAIL).assertDoesNotExist()
        }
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
