package com.minimappr.field.ui.live

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextOverflow
import com.minimappr.field.ui.components.FieldStatusChip
import com.minimappr.field.ui.components.FieldSyncDot
import com.minimappr.field.ui.theme.FieldSpacing

private const val HEADER_TITLE_MAXIMUM_LINES = 2

/**
 * Role and transport with Settings (when [onOpenSettings] is given) and
 * Stop, then each phone with its sync dot. The title may wrap to two lines
 * so "Joined <long phone name> · Cellular" stays readable on a 360 dp
 * screen. From [stackedLayoutMinimumFontScale] up the buttons move under
 * the title: beside it they would squeeze it to a few characters.
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun LiveHeader(header: LiveHeaderModel, onStop: () -> Unit, onOpenSettings: (() -> Unit)?, stackedLayoutMinimumFontScale: Float) {
    val stacked = LocalDensity.current.fontScale >= stackedLayoutMinimumFontScale
    Column(verticalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
        Row(modifier = Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text(
                header.title,
                style = MaterialTheme.typography.titleLarge,
                maxLines = HEADER_TITLE_MAXIMUM_LINES,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.weight(1f).semantics { heading() }.testTag(LiveScreenTestTags.HEADER_TITLE),
            )
            if (!stacked) LiveHeaderActions(onStop, onOpenSettings)
        }
        if (stacked) {
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End, verticalAlignment = Alignment.CenterVertically) {
                LiveHeaderActions(onStop, onOpenSettings)
            }
        }
        FlowRow(
            modifier = Modifier.fillMaxWidth().testTag(LiveScreenTestTags.PHONES),
            horizontalArrangement = Arrangement.spacedBy(FieldSpacing.medium),
            verticalArrangement = Arrangement.spacedBy(FieldSpacing.extraSmall),
        ) {
            header.phones.forEach { phone ->
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(FieldSpacing.extraSmall)) {
                    FieldSyncDot(phone.syncTone, phone.syncDescription, testTag = LiveScreenTestTags.phoneSyncDot(phone.nodeId))
                    Text(phone.displayName, style = MaterialTheme.typography.bodyMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
                }
            }
        }
    }
}

@Composable
private fun LiveHeaderActions(onStop: () -> Unit, onOpenSettings: (() -> Unit)?) {
    onOpenSettings?.let { open ->
        TextButton(onClick = open, modifier = Modifier.testTag(LiveScreenTestTags.SETTINGS)) { Text(LiveUserFacingText.SETTINGS) }
    }
    OutlinedButton(onClick = onStop, modifier = Modifier.testTag(LiveScreenTestTags.STOP)) { Text(LiveUserFacingText.STOP) }
}

/**
 * The plain status line, its detail rows (clocks, layout, last call; each
 * with a tone dot, so the colour is never the only signal) and, below them,
 * one chip per problem.
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun LiveStatusAndProblems(statusLine: String, statusDetails: List<LiveStatusDetail>, problemChips: List<LiveProblemChip>) {
    Text(statusLine, style = MaterialTheme.typography.bodyLarge, modifier = Modifier.testTag(LiveScreenTestTags.STATUS_LINE))
    statusDetails.forEach { detail ->
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
            FieldSyncDot(detail.tone, detail.text, testTag = LiveScreenTestTags.statusDetailDot(detail.kind))
            Text(detail.text, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.testTag(LiveScreenTestTags.statusDetail(detail.kind)))
        }
    }
    if (problemChips.isEmpty()) return
    FlowRow(
        modifier = Modifier.fillMaxWidth().testTag(LiveScreenTestTags.PROBLEM_CHIPS),
        horizontalArrangement = Arrangement.spacedBy(FieldSpacing.small),
        verticalArrangement = Arrangement.spacedBy(FieldSpacing.small),
    ) {
        problemChips.forEach { chip -> FieldStatusChip(chip.label, chip.tone, testTag = LiveScreenTestTags.problemChip(chip.kind, chip.chainMemberId)) }
    }
}
