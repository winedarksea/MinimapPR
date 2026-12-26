package com.minimappr.field.ui.permissions

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.material3.Button
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import com.minimappr.field.permissions.FieldPermissionFeatureUse
import com.minimappr.field.permissions.FieldPermissionFlow
import com.minimappr.field.permissions.FieldPermissionStanding
import com.minimappr.field.permissions.FieldRuntimePermission
import com.minimappr.field.permissions.optionalPermissionToOffer
import com.minimappr.field.ui.components.FieldCard
import com.minimappr.field.ui.components.FieldSectionHeader
import com.minimappr.field.ui.start.StartFlowScaffold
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
    val buttonModifier = Modifier.fillMaxWidth().heightIn(min = FieldSpacing.minimumTouchTarget)
    StartFlowScaffold(title = FieldPermissionText.entryTitle(permission, standing), screenTestTag = FieldPermissionTestTags.ENTRY_SCREEN, modifier = modifier) {
        Text(
            FieldPermissionText.purpose(permission),
            style = MaterialTheme.typography.bodyLarge,
            modifier = Modifier.testTag(FieldPermissionTestTags.ENTRY_EXPLANATION),
        )
        FieldPermissionText.wayForward(permission, standing)?.let { Text(it, style = MaterialTheme.typography.bodyMedium) }
        if (standing.askingAgainCanHelp) {
            Button(onClick = onAsk, modifier = buttonModifier.testTag(FieldPermissionTestTags.ENTRY_ASK)) {
                Text(if (standing == FieldPermissionStanding.NOT_ASKED) FieldPermissionText.CONTINUE else FieldPermissionText.TRY_AGAIN)
            }
        }
        if (standing.systemSettingsCanHelp) {
            FilledTonalButton(onClick = onOpenSystemSettings, modifier = buttonModifier.testTag(FieldPermissionTestTags.ENTRY_OPEN_SETTINGS)) {
                Text(FieldPermissionText.OPEN_ANDROID_SETTINGS)
            }
        }
        OutlinedButton(onClick = onBack, modifier = buttonModifier.testTag(FieldPermissionTestTags.ENTRY_BACK)) { Text(FieldPermissionText.BACK) }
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
) {
    FieldCard(modifier = modifier, testTag = FieldPermissionTestTags.card(permission)) {
        Text(FieldPermissionText.name(permission), style = MaterialTheme.typography.titleMedium)
        Text(FieldPermissionText.purpose(permission), style = MaterialTheme.typography.bodyMedium)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
            FilledTonalButton(
                onClick = onAllow,
                modifier = Modifier.heightIn(min = FieldSpacing.minimumTouchTarget).testTag(FieldPermissionTestTags.cardAllow(permission)),
            ) { Text(allowLabel(standing)) }
            AndroidSettingsButtonBesideAllow(standing, FieldPermissionTestTags.cardOpenSettings(permission), onOpenSystemSettings)
            onNotNow?.let {
                TextButton(
                    onClick = it,
                    modifier = Modifier.heightIn(min = FieldSpacing.minimumTouchTarget).testTag(FieldPermissionTestTags.cardNotNow(permission)),
                ) { Text(FieldPermissionText.NOT_NOW) }
            }
        }
    }
}

/** During a run: at most one optional permission, or nothing. */
@Composable
fun FieldOptionalPermissionOffer(permissions: FieldPermissionFlow, use: FieldPermissionFeatureUse, modifier: Modifier = Modifier) {
    val state by permissions.state.collectAsState()
    val offered = state.optionalPermissionToOffer(use) ?: return
    FieldPermissionCard(
        offered,
        state.standingOf(offered),
        onAllow = { permissions.askForOptional(offered) },
        onNotNow = { permissions.declineOffer(offered) },
        onOpenSystemSettings = { permissions.openSystemSettings(offered) },
        modifier = modifier,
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
fun FieldPermissionSettingsSection(permissions: FieldPermissionFlow, modifier: Modifier = Modifier) {
    val state by permissions.state.collectAsState()
    val shown = state.standings.filterValues { it != FieldPermissionStanding.NOT_NEEDED_ON_THIS_ANDROID }
    if (shown.isEmpty()) return
    Column(modifier = modifier.testTag(FieldPermissionTestTags.SETTINGS_SECTION)) {
        FieldSectionHeader(title = FieldPermissionText.SETTINGS_SECTION)
        FieldCard {
            shown.forEach { (permission, standing) ->
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("${FieldPermissionText.name(permission)}: ${FieldPermissionText.standingLabel(standing)}", style = MaterialTheme.typography.bodyLarge)
                        Text(
                            FieldPermissionText.purpose(permission),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    if (!standing.isUsable) {
                        TextButton(
                            onClick = { permissions.askForOptional(permission) },
                            modifier = Modifier.heightIn(min = FieldSpacing.minimumTouchTarget).testTag(FieldPermissionTestTags.settingsAction(permission)),
                        ) { Text(allowLabel(standing)) }
                    }
                }
                AndroidSettingsButtonBesideAllow(standing, FieldPermissionTestTags.settingsOpenSettings(permission)) { permissions.openSystemSettings(permission) }
            }
        }
    }
}

/** Whenever "Allow" may do nothing because Android no longer shows its dialog, the sure way is offered too. */
@Composable
private fun AndroidSettingsButtonBesideAllow(standing: FieldPermissionStanding, testTag: String, onOpenSystemSettings: () -> Unit) {
    if (!standing.askingAgainCanHelp || !standing.systemSettingsCanHelp) return
    TextButton(onClick = onOpenSystemSettings, modifier = Modifier.heightIn(min = FieldSpacing.minimumTouchTarget).testTag(testTag)) {
        Text(FieldPermissionText.OPEN_ANDROID_SETTINGS)
    }
}

private fun allowLabel(standing: FieldPermissionStanding): String =
    if (standing.askingAgainCanHelp) FieldPermissionText.ALLOW else FieldPermissionText.OPEN_ANDROID_SETTINGS
