package com.minimappr.field.ui.settings

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.platform.testTag
import com.minimappr.field.ui.theme.FieldSpacing
import com.minimappr.field.ui.theme.fieldScreenInsetsPadding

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
    Surface(modifier = modifier.fillMaxSize().testTag(FieldSettingsTestTags.SCREEN)) {
        Column(
            modifier = Modifier.fieldScreenInsetsPadding().verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(FieldSpacing.sectionGap),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                TextButton(
                    onClick = navigation.onBack,
                    modifier = Modifier.heightIn(min = FieldSpacing.minimumTouchTarget).testTag(FieldSettingsTestTags.BACK),
                ) { Text(FieldSettingsUserFacingText.BACK) }
                Text(FieldSettingsUserFacingText.TITLE, style = MaterialTheme.typography.headlineSmall, modifier = Modifier.semantics { heading() })
            }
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
}
