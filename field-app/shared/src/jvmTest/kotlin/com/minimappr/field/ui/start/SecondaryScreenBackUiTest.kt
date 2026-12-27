@file:OptIn(ExperimentalTestApi::class)

package com.minimappr.field.ui.start

import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.hasClickAction
import androidx.compose.ui.test.hasContentDescriptionExactly
import androidx.compose.ui.test.hasScrollAction
import androidx.compose.ui.test.hasTestTag
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTouchInput
import androidx.compose.ui.test.swipeUp
import com.minimappr.field.heard.HeardSession
import com.minimappr.field.heard.HeardSessionKeeper
import com.minimappr.field.permissions.FakeFieldPermissionPlatform
import com.minimappr.field.permissions.FieldPermissionFlow
import com.minimappr.field.permissions.permissionsRequiredToEnter
import com.minimappr.field.session.entry.HostingBlocker
import com.minimappr.field.session.entry.HostingReadiness
import com.minimappr.field.session.entry.HostingReadinessByChoice
import com.minimappr.field.session.entry.SessionEntryFailure
import com.minimappr.field.session.entry.SessionEntryPreparationStep
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.ui.FieldAppServices
import com.minimappr.field.ui.heard.HeardSessionTestTags
import com.minimappr.field.ui.live.assertNothingCutOffAndEveryTargetLargeEnough
import com.minimappr.field.ui.live.runSmallPhoneUiTest
import com.minimappr.field.ui.permissions.FieldPermissionTestTags
import com.minimappr.field.ui.settings.FieldSettingsTestTags
import kotlin.test.Test
import kotlin.test.assertEquals

/** One Back on every screen but Start and Live: an arrow at the top left that does what the phone's own Back does. */
class SecondaryScreenBackUiTest {
    private class OpenApp(val test: ComposeUiTest, val coordinator: FakeSessionEntryCoordinator, val permissions: FieldPermissionFlow, val heard: HeardSessionKeeper) {
        fun tap(tag: String, scrolled: Boolean = false) {
            test.onNodeWithTag(tag).also { if (scrolled) it.performScrollTo() }.performClick()
            test.waitForIdle()
        }

        fun enter(state: SessionEntryState) {
            coordinator.state.value = state
            test.waitForIdle()
        }
    }

    private class SecondaryScreen(val name: String, val open: OpenApp.() -> Unit)

    private val screens = listOf(
        SecondaryScreen("Join") { tap(StartFlowTestTags.START_JOIN, scrolled = true) },
        SecondaryScreen("Host") { tap(StartFlowTestTags.START_HOST, scrolled = true) },
        SecondaryScreen("Relay setup") {
            tap(StartFlowTestTags.START_HOST, scrolled = true)
            tap(StartFlowTestTags.HOST_RELAY_SETUP, scrolled = true)
        },
        SecondaryScreen("Sounds to report") { tap(StartFlowTestTags.START_SOUNDS, scrolled = true) },
        SecondaryScreen("Settings") { tap(StartFlowTestTags.START_SETTINGS) },
        SecondaryScreen("Chirp lab") {
            tap(StartFlowTestTags.START_SETTINGS)
            tap(FieldSettingsTestTags.DEVELOPER_CHIRP_LAB, scrolled = true)
        },
        SecondaryScreen("Preparing") { enter(SessionEntryState.Preparing(SessionEntryPreparationStep.REQUESTING_PERMISSIONS)) },
        SecondaryScreen("Failed") { enter(SessionEntryState.Failed(SessionEntryFailure.NoInternetConnection)) },
        SecondaryScreen("Permission") {
            permissions.beginEntry(permissionsRequiredToEnter(null, attended = true), attended = true)
            test.waitForIdle()
        },
        SecondaryScreen("Heard this session") {
            heard.onRunEnded(HeardSession(0, 60_000, emptyList()))
            test.waitForIdle()
        },
    )

    /** The screens told apart by their own tag. */
    private val screenTags = listOf(
        StartFlowTestTags.START_SCREEN, StartFlowTestTags.JOIN_SCREEN, StartFlowTestTags.HOST_SCREEN, StartFlowTestTags.RELAY_SETUP_SCREEN,
        StartFlowTestTags.SOUND_CHOICE_SCREEN, StartFlowTestTags.DEVELOPER_TOOLS_SCREEN,
        FieldSettingsTestTags.SCREEN, StartFlowTestTags.PREPARING_SCREEN, StartFlowTestTags.FAILED_SCREEN,
        FieldPermissionTestTags.ENTRY_SCREEN, HeardSessionTestTags.SCREEN,
    )

    private fun ComposeUiTest.shownScreens() = screenTags.filter { onAllNodes(hasTestTag(it)).fetchSemanticsNodes().isNotEmpty() }

    private fun onScreen(screen: SecondaryScreen, fontScale: Float = 1f, check: ComposeUiTest.(StartFlowUiHarness) -> Unit) = runSmallPhoneUiTest(fontScale) {
        val relayMissing = HostingReadinessByChoice(HostingReadiness.Ready, HostingReadiness.Blocked(listOf(HostingBlocker.RELAY_NOT_CONFIGURED)))
        val coordinator = FakeSessionEntryCoordinator(initialReadiness = relayMissing)
        val permissions = FieldPermissionFlow(FakeFieldPermissionPlatform(), onEntryPermitted = {})
        val heard = HeardSessionKeeper()
        val services = startFlowTestServices(coordinator, relayUrl = null).run {
            FieldAppServices(sessionEntry, settingsStore, modelStore, settingsValidator, classifierChainEditor, appVersionText, permissions, heard)
        }
        val harness = StartFlowUiHarness(this, services)
        waitForIdle()
        screen.open(OpenApp(this, coordinator, permissions, heard))
        check(harness)
    }

    private val back = hasContentDescriptionExactly("Back") and hasClickAction()

    @Test
    fun everyOneHasTheSameArrowBesideItsTitle() {
        val places = screens.map { screen ->
            var bounds: Any? = null
            onScreen(screen) {
                val node = onNode(back).assertIsDisplayed().fetchSemanticsNode("${screen.name} has no Back")
                assertEquals(Role.Button, node.config[SemanticsProperties.Role], screen.name)
                val title = onAllNodes(SemanticsMatcher.keyIsDefined(SemanticsProperties.Heading)).fetchSemanticsNodes().filter { !it.boundsInRoot.isEmpty }.minBy { it.boundsInRoot.top }
                val middle = title.boundsInRoot.center.y
                assertEquals(true, middle in node.boundsInRoot.top..node.boundsInRoot.bottom && title.boundsInRoot.left >= node.boundsInRoot.right, "${screen.name}: beside the title")
                bounds = node.boundsInRoot
            }
            bounds
        }
        assertEquals(1, places.toSet().size, "the same place on every screen: ${screens.map { it.name }.zip(places)}")
    }

    @Test
    fun itDoesWhatThePhonesOwnBackDoes() {
        for (screen in screens) {
            lateinit var afterArrow: List<String>
            onScreen(screen) {
                val before = shownScreens()
                onNode(back).performClick()
                waitForIdle()
                afterArrow = shownScreens()
                assertEquals(true, afterArrow.isNotEmpty() && afterArrow != before, "${screen.name}: went to $afterArrow")
            }
            onScreen(screen) { harness ->
                harness.systemBack()
                assertEquals(shownScreens(), afterArrow, screen.name)
            }
        }
    }

    @Test
    fun itStaysInReachWhenTheScreenIsScrolledAndTheTextIsLarge() {
        for (screen in screens) for (fontScale in listOf(1.3f, 2f)) onScreen(screen, fontScale) {
            val scrollable = onAllNodes(hasScrollAction()).fetchSemanticsNodes()
            if (scrollable.isNotEmpty()) repeat(4) { onAllNodes(hasScrollAction())[0].performTouchInput { swipeUp() } }
            waitForIdle()
            onNode(back).assertIsDisplayed()
            try {
                assertNothingCutOffAndEveryTargetLargeEnough()
            } catch (wrong: AssertionError) {
                throw AssertionError("${screen.name} at $fontScale: ${wrong.message}", wrong)
            }
        }
    }
}
