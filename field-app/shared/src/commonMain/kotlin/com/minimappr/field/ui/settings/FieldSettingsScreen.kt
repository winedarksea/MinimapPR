package com.minimappr.field.ui.settings

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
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
