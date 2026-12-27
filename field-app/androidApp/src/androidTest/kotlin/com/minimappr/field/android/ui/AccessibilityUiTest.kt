package com.minimappr.field.android.ui

import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertHeightIsAtLeast
import androidx.compose.ui.test.assertWidthIsAtLeast
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.dp
import androidx.test.ext.junit.runners.AndroidJUnit4
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.ui.FieldApp
import com.minimappr.field.ui.FieldAppActions
import com.minimappr.field.ui.live.LiveScreenTestTags
import com.minimappr.field.ui.start.StartFlowTestTags
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

/** 48 dp touch targets and a usable Live header at 2x font scale (the device's own screen width). */
@RunWith(AndroidJUnit4::class)
class AccessibilityUiTest {
    @get:Rule
    val composeRule = createComposeRule()

    private val minimumTouchTarget = 48.dp
    private val largeFontScale = 2f

    private fun showApp(entryState: SessionEntryState, fontScale: Float? = null) {
        val services = fieldAppUiTestServices(FakeSessionEntryCoordinator(initialState = entryState)).first
        composeRule.setContent {
            val density = LocalDensity.current
            CompositionLocalProvider(LocalDensity provides Density(density.density, fontScale ?: density.fontScale)) {
                FieldApp(FieldServiceStatus(), ffiSurfaceVersion = 0, discoveredHosts = emptyList(), actions = FieldAppActions(), services = services)
            }
        }
    }

    @Test
    fun startChoicesAndSettingsMeetTheTouchTarget() {
        showApp(SessionEntryState.Idle)
        // In the bar, which does not scroll.
        composeRule.onNodeWithTag(StartFlowTestTags.START_SETTINGS).assertIsDisplayed().assertHeightIsAtLeast(minimumTouchTarget).assertWidthIsAtLeast(minimumTouchTarget)
        listOf(StartFlowTestTags.START_SOUNDS, StartFlowTestTags.START_JOIN, StartFlowTestTags.START_HOST, StartFlowTestTags.START_SOLO).forEach { tag ->
            composeRule.onNodeWithTag(tag).performScrollTo().assertHeightIsAtLeast(minimumTouchTarget).assertWidthIsAtLeast(minimumTouchTarget)
        }
    }

    @Test
    fun liveHeaderButtonsStayReachableAtLargeFontScale() {
        showApp(SessionEntryState.HostingWifi(listOf("192.168.1.20:47480"), memberCount = 1), fontScale = largeFontScale)
        composeRule.onNodeWithTag(LiveScreenTestTags.HEADER_TITLE).assertIsDisplayed()
        listOf(LiveScreenTestTags.STOP, LiveScreenTestTags.SETTINGS).forEach { tag ->
            composeRule.onNodeWithTag(tag).performScrollTo().assertIsDisplayed()
                .assertHeightIsAtLeast(minimumTouchTarget).assertWidthIsAtLeast(minimumTouchTarget)
        }
    }
}
