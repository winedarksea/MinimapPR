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
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.style.TextOverflow
import com.minimappr.field.ui.components.FieldStatusChip
import com.minimappr.field.ui.components.FieldSyncDot
import com.minimappr.field.ui.theme.FieldSpacing

/** Role and transport with Stop, then each phone with its sync dot. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun LiveHeader(header: LiveHeaderModel, onStop: () -> Unit) {
    Column(verticalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
        Row(modifier = Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text(
                header.title,
                style = MaterialTheme.typography.titleLarge,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.weight(1f).testTag(LiveScreenTestTags.HEADER_TITLE),
            )
            OutlinedButton(onClick = onStop, modifier = Modifier.testTag(LiveScreenTestTags.STOP)) { Text("Stop") }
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

/** The plain status line and, below it, one chip per problem. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun LiveStatusAndProblems(statusLine: String, problemChips: List<LiveProblemChip>) {
    Text(statusLine, style = MaterialTheme.typography.bodyLarge, modifier = Modifier.testTag(LiveScreenTestTags.STATUS_LINE))
    if (problemChips.isEmpty()) return
    FlowRow(
        modifier = Modifier.fillMaxWidth().testTag(LiveScreenTestTags.PROBLEM_CHIPS),
        horizontalArrangement = Arrangement.spacedBy(FieldSpacing.small),
        verticalArrangement = Arrangement.spacedBy(FieldSpacing.small),
    ) {
        problemChips.forEach { chip -> FieldStatusChip(chip.label, chip.tone, testTag = LiveScreenTestTags.problemChip(chip.kind)) }
    }
}
