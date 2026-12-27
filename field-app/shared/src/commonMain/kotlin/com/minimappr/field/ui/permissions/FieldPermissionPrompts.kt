package com.minimappr.field.ui.permissions

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.permissions.FieldPermissionFeatureUse
import com.minimappr.field.permissions.FieldPermissionFlow
import com.minimappr.field.permissions.FieldPermissionStanding
import com.minimappr.field.permissions.FieldRuntimePermission
import com.minimappr.field.permissions.optionalPermissionToOffer
import com.minimappr.field.ui.components.FieldButton
import com.minimappr.field.ui.components.FieldButtonRole
import com.minimappr.field.ui.components.FieldCard
import com.minimappr.field.ui.components.FieldScreenScaffold
import com.minimappr.field.ui.components.FieldSectionHeader
import com.minimappr.field.ui.components.FieldTopBarBack
import com.minimappr.field.ui.theme.FieldSpacing

/** Full screen while a start waits for [permission]: why it is needed, then ask, try again or go to Android's settings. */
@Composable
fun FieldEntryPermissionScreen(
    permission: FieldRuntimePermission,
    standing: FieldPermissionStanding,
    onAsk: () -> Unit,
    onOpenSystemSettings: () -> Unit,
    onBack: () -> Unit,
    modifier: Modifier = Modifier,
) {
    FieldScreenScaffold(
        title = FieldPermissionText.entryTitle(permission, standing),
        screenTestTag = FieldPermissionTestTags.ENTRY_SCREEN,
        modifier = modifier,
        back = FieldTopBarBack(onBack, FieldPermissionTestTags.ENTRY_BACK),
    ) {
        Text(
            FieldPermissionText.purpose(permission),
            style = MaterialTheme.typography.bodyLarge,
            modifier = Modifier.testTag(FieldPermissionTestTags.ENTRY_EXPLANATION),
        )
        FieldPermissionText.wayForward(permission, standing)?.let { Text(it, style = MaterialTheme.typography.bodyMedium) }
        if (standing.askingAgainCanHelp) {
            FieldButton(
                if (standing == FieldPermissionStanding.NOT_ASKED) FieldPermissionText.CONTINUE else FieldPermissionText.TRY_AGAIN,
                FieldButtonRole.MAIN, onAsk, Modifier.fillMaxWidth().testTag(FieldPermissionTestTags.ENTRY_ASK),
            )
        }
        if (standing.systemSettingsCanHelp) {
            FieldButton(
                FieldPermissionText.OPEN_ANDROID_SETTINGS,
                // The main action once Android no longer shows its own dialog.
                if (standing.askingAgainCanHelp) FieldButtonRole.SECONDARY else FieldButtonRole.MAIN,
                onOpenSystemSettings, Modifier.fillMaxWidth().testTag(FieldPermissionTestTags.ENTRY_OPEN_SETTINGS),
            )
        }
    }
}

/** An optional permission next to the feature that uses it; [onNotNow] null hides "Not now". */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun FieldPermissionCard(
    permission: FieldRuntimePermission,
    standing: FieldPermissionStanding,
    onAllow: () -> Unit,
    onNotNow: (() -> Unit)?,
    onOpenSystemSettings: () -> Unit,
    modifier: Modifier = Modifier,
    reportedSounds: Set<FieldReportableSoundCategory> = emptySet(),
) {
    FieldCard(modifier = modifier, testTag = FieldPermissionTestTags.card(permission)) {
        Text(FieldPermissionText.name(permission), style = MaterialTheme.typography.titleMedium)
        Text(FieldPermissionText.purpose(permission, reportedSounds), style = MaterialTheme.typography.bodyMedium)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
            FieldButton(allowLabel(standing), FieldButtonRole.SECONDARY, onAllow, Modifier.testTag(FieldPermissionTestTags.cardAllow(permission)))
            AndroidSettingsButtonBesideAllow(standing, FieldPermissionTestTags.cardOpenSettings(permission), onOpenSystemSettings)
            onNotNow?.let {
                FieldButton(FieldPermissionText.NOT_NOW, FieldButtonRole.MINOR, it, Modifier.testTag(FieldPermissionTestTags.cardNotNow(permission)))
            }
        }
    }
}

/** During a run: at most one optional permission, or nothing. */
@Composable
fun FieldOptionalPermissionOffer(
    permissions: FieldPermissionFlow,
    use: FieldPermissionFeatureUse,
    reportedSounds: Set<FieldReportableSoundCategory>,
    modifier: Modifier = Modifier,
) {
    val state by permissions.state.collectAsState()
    val offered = state.optionalPermissionToOffer(use) ?: return
    FieldPermissionCard(
        offered,
        state.standingOf(offered),
        onAllow = { permissions.askForOptional(offered) },
        onNotNow = { permissions.declineOffer(offered) },
        onOpenSystemSettings = { permissions.openSystemSettings(offered) },
        modifier = modifier,
        reportedSounds = reportedSounds,
    )
}

/** Local network next to the list of nearby sessions, which stays empty without it. */
@Composable
fun FieldNearbySessionsPermission(permissions: FieldPermissionFlow, modifier: Modifier = Modifier) {
    val state by permissions.state.collectAsState()
    val standing = state.standingOf(FieldRuntimePermission.LOCAL_NETWORK)
    if (standing.isUsable) return
    FieldPermissionCard(
        FieldRuntimePermission.LOCAL_NETWORK, standing,
        onAllow = { permissions.askForOptional(FieldRuntimePermission.LOCAL_NETWORK) }, onNotNow = null,
        onOpenSystemSettings = { permissions.openSystemSettings(FieldRuntimePermission.LOCAL_NETWORK) }, modifier = modifier,
    )
}

/** Settings: every permission of this Android version, its state, and the way back from a refusal. */
@Composable
fun FieldPermissionSettingsSection(permissions: FieldPermissionFlow, reportedSounds: Set<FieldReportableSoundCategory>, modifier: Modifier = Modifier) {
    val state by permissions.state.collectAsState()
    val shown = state.standings.filterValues { it != FieldPermissionStanding.NOT_NEEDED_ON_THIS_ANDROID }
    if (shown.isEmpty()) return
    Column(modifier = modifier.testTag(FieldPermissionTestTags.SETTINGS_SECTION)) {
        FieldSectionHeader(title = FieldPermissionText.SETTINGS_SECTION)
        FieldCard {
            shown.entries.forEachIndexed { index, (permission, standing) ->
                if (index > 0) HorizontalDivider()
                PermissionStandingRow(permission, standing, permissions, reportedSounds)
            }
        }
    }
}

/** The buttons go under the text, which keeps the full width for large text. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun PermissionStandingRow(
    permission: FieldRuntimePermission,
    standing: FieldPermissionStanding,
    permissions: FieldPermissionFlow,
    reportedSounds: Set<FieldReportableSoundCategory>,
) {
    Column(verticalArrangement = Arrangement.spacedBy(FieldSpacing.headingToDescription)) {
        Text("${FieldPermissionText.name(permission)}: ${FieldPermissionText.standingLabel(standing)}", style = MaterialTheme.typography.bodyLarge)
        Text(FieldPermissionText.purpose(permission, reportedSounds), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        if (standing.isUsable) return@Column
        FlowRow(horizontalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
            FieldButton(
                allowLabel(standing), FieldButtonRole.SECONDARY,
                onClick = { permissions.askForOptional(permission) },
                modifier = Modifier.testTag(FieldPermissionTestTags.settingsAction(permission)),
            )
            AndroidSettingsButtonBesideAllow(standing, FieldPermissionTestTags.settingsOpenSettings(permission)) { permissions.openSystemSettings(permission) }
        }
    }
}

/** Whenever "Allow" may do nothing because Android no longer shows its dialog, the sure way is offered too. */
@Composable
private fun AndroidSettingsButtonBesideAllow(standing: FieldPermissionStanding, testTag: String, onOpenSystemSettings: () -> Unit) {
    if (!standing.askingAgainCanHelp || !standing.systemSettingsCanHelp) return
    FieldButton(FieldPermissionText.OPEN_ANDROID_SETTINGS, FieldButtonRole.MINOR, onOpenSystemSettings, Modifier.testTag(testTag))
}

private fun allowLabel(standing: FieldPermissionStanding): String =
    if (standing.askingAgainCanHelp) FieldPermissionText.ALLOW else FieldPermissionText.OPEN_ANDROID_SETTINGS
