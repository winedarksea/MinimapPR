package com.minimappr.field.ui.settings

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import com.minimappr.field.ui.components.FieldCard
import com.minimappr.field.ui.components.FieldSectionHeader
import com.minimappr.field.ui.theme.FieldSpacing

@Composable
internal fun FieldSettingsAboutSection(state: FieldSettingsAboutSectionState, navigation: FieldSettingsNavigation) {
    Column(modifier = Modifier.testTag(FieldSettingsTestTags.SECTION_ABOUT), verticalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
        FieldSectionHeader(title = FieldSettingsUserFacingText.ABOUT_SECTION, testTag = "${FieldSettingsTestTags.SECTION_ABOUT}-header")
        FieldCard {
            Text(FieldSettingsUserFacingText.appVersion(state.appVersionText), style = MaterialTheme.typography.bodyLarge, modifier = Modifier.testTag(FieldSettingsTestTags.APP_VERSION))
        }
        FieldCard {
            Text(FieldSettingsUserFacingText.ABOUT_MODELS, style = MaterialTheme.typography.titleSmall)
            state.modelLicences.forEach { row ->
                Text("${row.displayName} — ${row.licence.licenceName}", style = MaterialTheme.typography.bodyMedium)
                Text(row.licence.attribution, style = MaterialTheme.typography.bodySmall)
                row.licence.distributionCaveat?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
            }
        }
        FieldCard {
            Text(FieldSettingsUserFacingText.OPEN_SOURCE_LIBRARIES, style = MaterialTheme.typography.titleSmall)
            state.libraryNotices.forEach { notice ->
                Text("${notice.libraryName} — ${notice.licenceKind.displayName}", style = MaterialTheme.typography.bodyMedium)
                Text("${notice.copyrightNotice}. ${notice.sourceUrl}", style = MaterialTheme.typography.bodySmall)
            }
            HorizontalDivider()
            state.libraryNotices.map { it.licenceKind }.distinct().forEach { kind -> LicenceTextExpander(kind) }
        }
        FieldCard {
            Text(FieldSettingsUserFacingText.DEVELOPER_TOOLS, style = MaterialTheme.typography.titleSmall)
            OutlinedButton(
                onClick = navigation.onOpenChirpLab,
                modifier = Modifier.fillMaxWidth().heightIn(min = FieldSpacing.minimumTouchTarget).testTag(FieldSettingsTestTags.DEVELOPER_CHIRP_LAB),
            ) { Text(FieldSettingsUserFacingText.CHIRP_LAB) }
            OutlinedButton(
                onClick = navigation.onOpenSyncStatus,
                modifier = Modifier.fillMaxWidth().heightIn(min = FieldSpacing.minimumTouchTarget).testTag(FieldSettingsTestTags.DEVELOPER_SYNC_STATUS),
            ) { Text(FieldSettingsUserFacingText.SYNC_STATUS_PANEL) }
        }
    }
}

/** Full licence text, collapsed by default (the Apache text is ~10 kB). Expansion is view-only state. */
@Composable
private fun LicenceTextExpander(kind: FieldOpenSourceLicenceKind) {
    var expanded by rememberSaveable(kind) { mutableStateOf(false) }
    TextButton(
        onClick = { expanded = !expanded },
        modifier = Modifier.heightIn(min = FieldSpacing.minimumTouchTarget).testTag(FieldSettingsTestTags.licenceTextToggle(kind)),
    ) { Text(if (expanded) FieldSettingsUserFacingText.hideLicence(kind.displayName) else FieldSettingsUserFacingText.showLicence(kind.displayName)) }
    if (expanded) Text(FieldOpenSourceLicenceTexts.textFor(kind), style = MaterialTheme.typography.bodySmall)
}
