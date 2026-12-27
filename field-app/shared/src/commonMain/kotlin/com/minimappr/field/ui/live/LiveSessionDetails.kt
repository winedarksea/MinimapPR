package com.minimappr.field.ui.live

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import com.minimappr.field.ui.components.FieldSectionHeader
import com.minimappr.field.ui.components.FieldSectionHeaderAction
import com.minimappr.field.ui.components.FieldStatusChip
import com.minimappr.field.ui.components.FieldSyncDot
import com.minimappr.field.ui.theme.FieldSpacing
import com.minimappr.field.ui.theme.FieldStatusTone

/** One chip per problem, or nothing while healthy. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun LiveProblemChips(problemChips: List<LiveProblemChip>) {
    if (problemChips.isEmpty()) return
    FlowRow(
        modifier = Modifier.fillMaxWidth().testTag(LiveScreenTestTags.PROBLEM_CHIPS),
        horizontalArrangement = Arrangement.spacedBy(FieldSpacing.small),
        verticalArrangement = Arrangement.spacedBy(FieldSpacing.small),
    ) {
        problemChips.forEach { chip -> FieldStatusChip(chip.label, chip.tone, testTag = LiveScreenTestTags.problemChip(chip.kind, chip.chainMemberId)) }
    }
}

/**
 * Clocks, layout, last call and the phones of the session. What someone
 * has to act on (a warning) is always shown; the rest waits behind Show.
 */
@Composable
internal fun LiveSessionDetails(statusDetails: List<LiveStatusDetail>, phones: List<LiveHeaderPhone>) {
    val (needingAction, healthy) = statusDetails.partition { it.tone == FieldStatusTone.WARNING || it.tone == FieldStatusTone.PROBLEM }
    needingAction.forEach { StatusDetailRow(it) }
    if (healthy.isEmpty() && phones.all { it.isSelf }) return
    var expanded by rememberSaveable { mutableStateOf(false) }
    FieldSectionHeader(
        title = LiveUserFacingText.SESSION_DETAILS_HEADER,
        action = FieldSectionHeaderAction(
            label = if (expanded) LiveUserFacingText.HIDE else LiveUserFacingText.SHOW,
            onClick = { expanded = !expanded },
            testTag = LiveScreenTestTags.DETAILS_TOGGLE,
        ),
    )
    if (!expanded) return
    healthy.forEach { StatusDetailRow(it) }
    // Every phone the session ever had: the bar counts the connected ones.
    Column(modifier = Modifier.testTag(LiveScreenTestTags.PHONES), verticalArrangement = Arrangement.spacedBy(FieldSpacing.extraSmall)) {
        Text(LiveUserFacingText.PHONES_SEEN, style = MaterialTheme.typography.bodyMedium)
        phones.forEach { phone ->
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
                FieldSyncDot(phone.syncTone, phone.syncDescription, testTag = LiveScreenTestTags.phoneSyncDot(phone.nodeId))
                Text(phone.syncDescription, style = MaterialTheme.typography.bodyMedium)
            }
        }
    }
}

/** A tone dot beside its words, so the colour is never the only signal. */
@Composable
private fun StatusDetailRow(detail: LiveStatusDetail) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
        FieldSyncDot(detail.tone, detail.text, testTag = LiveScreenTestTags.statusDetailDot(detail.kind))
        Text(detail.text, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.testTag(LiveScreenTestTags.statusDetail(detail.kind)))
    }
}
