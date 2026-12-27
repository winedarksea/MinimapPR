package com.minimappr.field.ui.settings

import androidx.compose.foundation.relocation.BringIntoViewRequester
import androidx.compose.foundation.relocation.bringIntoViewRequester
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import com.minimappr.field.ui.components.FieldScreenScaffold
import com.minimappr.field.ui.components.FieldTopBarBack

/** Where Settings leads; routing is the app shell's (U4). */
data class FieldSettingsNavigation(
    val onBack: () -> Unit,
    /** Developer tools: the existing Chirp lab screen. */
    val onOpenChirpLab: () -> Unit,
    /** Developer tools: the existing session sync-status panel. */
    val onOpenSyncStatus: () -> Unit,
)

/** Settings bound to a [FieldSettingsController]. */
@Composable
fun FieldSettingsRoute(controller: FieldSettingsController, navigation: FieldSettingsNavigation, modifier: Modifier = Modifier, permissionsSection: @Composable () -> Unit = {}) {
    val state by controller.state.collectAsState()
    FieldSettingsScreen(state = state, onIntent = controller::onIntent, navigation = navigation, modifier = modifier, permissionsSection = permissionsSection)
}

/** Scrolled to: the field it is about can be far from where Back was tapped. */
@Composable
private fun NotSavedOnLeaving(text: String) {
    val requester = remember { BringIntoViewRequester() }
    val focus = LocalFocusManager.current
    LaunchedEffect(text) {
        // A field with the focus keeps itself in view; and this line has no place before the next frame.
        focus.clearFocus()
        withFrameNanos {}
        requester.bringIntoView()
    }
    Text(
        text,
        style = MaterialTheme.typography.bodyLarge,
        color = MaterialTheme.colorScheme.error,
        modifier = Modifier.bringIntoViewRequester(requester).semantics { liveRegion = LiveRegionMode.Polite }.testTag(FieldSettingsTestTags.NOT_SAVED_ON_LEAVING),
    )
}

/** Stateless Settings screen: renders [state], reports user actions through [onIntent]. */
@Composable
fun FieldSettingsScreen(
    state: FieldSettingsScreenState,
    onIntent: (FieldSettingsIntent) -> Unit,
    navigation: FieldSettingsNavigation,
    modifier: Modifier = Modifier,
    permissionsSection: @Composable () -> Unit = {},
) {
    FieldScreenScaffold(
        title = FieldSettingsUserFacingText.TITLE,
        screenTestTag = FieldSettingsTestTags.SCREEN,
        modifier = modifier,
        back = FieldTopBarBack(navigation.onBack, FieldSettingsTestTags.BACK),
    ) {
        state.notSavedOnLeaving?.let { NotSavedOnLeaving(it) }
        if (state.sessionSettingsAreHostControlled) {
            Text(
                FieldSettingsUserFacingText.JOINED_SESSION_EXPLANATION,
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        FieldSettingsPhoneSection(state.phone, onIntent)
        permissionsSection()
        FieldSettingsSoundCategoriesSection(state.soundCategories, onIntent)
        FieldSettingsChirpsSection(state.chirps, onIntent)
        FieldSettingsConnectionSection(state.connection, onIntent)
        FieldSettingsAboutSection(state.about, navigation)
    }
}
