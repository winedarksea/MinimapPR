package com.minimappr.field.ui.settings

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.heightIn
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import com.minimappr.field.ui.components.FieldCard
import com.minimappr.field.ui.components.FieldSectionHeader
import com.minimappr.field.ui.components.FieldStatusChip
import com.minimappr.field.ui.theme.FieldSpacing
import kotlin.math.roundToInt

@Composable
internal fun FieldSettingsModelsSection(state: FieldSettingsModelsSectionState, onIntent: (FieldSettingsIntent) -> Unit) {
    Column(modifier = Modifier.testTag(FieldSettingsTestTags.SECTION_MODELS), verticalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
        FieldSectionHeader(title = FieldSettingsUserFacingText.MODELS_SECTION, supportingText = FieldSettingsUserFacingText.modelsOnThisPhone(state.totalBytesUsedOnDeviceText))
        if (state.readOnly) FieldSettingsSetByHostChip(FieldSettingsTestTags.MODELS_SET_BY_HOST)
        if (state.waitingForHostSettings) {
            Text(
                FieldSettingsUserFacingText.WAITING_FOR_HOST_MODELS,
                style = MaterialTheme.typography.bodyMedium,
                modifier = Modifier.testTag(FieldSettingsTestTags.MODELS_WAITING_FOR_HOST),
            )
        }
        state.chainProblem?.let { FieldSettingsInlineProblem(it, FieldSettingsTestTags.MODELS_CHAIN_PROBLEM) }
        state.groups.forEach { group -> ModelGroupCard(group, onIntent) }
    }
}

@Composable
private fun ModelGroupCard(group: FieldSettingsModelGroupRow, onIntent: (FieldSettingsIntent) -> Unit) {
    FieldCard(testTag = FieldSettingsTestTags.modelGroup(group.groupId)) {
        FieldSettingsSwitchRow(
            label = group.title,
            checked = group.switchedOn,
            enabled = group.switchEditable,
            testTag = FieldSettingsTestTags.modelGroupSwitch(group.groupId),
            onCheckedChange = { onIntent(FieldSettingsIntent.SetModelGroupEnabled(group.groupId, it)) },
            supportingText = if (group.members.size > 1) group.members.joinToString(" + ") { it.displayName } else null,
        )
        group.problem?.let { FieldSettingsInlineProblem(it, FieldSettingsTestTags.chainMemberProblem(group.groupId)) }
        group.members.forEachIndexed { index, member ->
            if (index > 0 || group.members.size > 1) HorizontalDivider()
            ModelMemberDetails(member, showName = group.members.size > 1, problemShownOnGroup = member.memberId == group.groupId, onIntent)
        }
    }
}

@Composable
private fun ModelMemberDetails(
    member: FieldSettingsModelMemberRow,
    showName: Boolean,
    problemShownOnGroup: Boolean,
    onIntent: (FieldSettingsIntent) -> Unit,
) {
    Column(modifier = Modifier.testTag(FieldSettingsTestTags.modelMember(member.memberId)), verticalArrangement = Arrangement.spacedBy(FieldSpacing.extraSmall)) {
        if (showName) Text(member.displayName, style = MaterialTheme.typography.titleSmall)
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
            FieldStatusChip(member.stateLabel.text, member.stateLabel.tone, testTag = FieldSettingsTestTags.modelMemberState(member.memberId))
            member.sizeText?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
        }
        member.sourceText?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
        FieldSettingsSliderRow(
            label = FieldSettingsUserFacingText.CONFIDENCE_THRESHOLD,
            value = member.minimumConfidence,
            range = member.thresholdRange,
            valueText = { "${(it * PERCENT).roundToInt()}%" },
            enabled = member.thresholdEditable,
            testTag = FieldSettingsTestTags.modelMemberThreshold(member.memberId),
            onValueCommitted = { onIntent(FieldSettingsIntent.SetMemberMinimumConfidence(member.memberId, it)) },
            // The group row already shows the root member's problem (switch edits report there too).
            problem = member.problem.takeUnless { problemShownOnGroup },
            problemTestTag = FieldSettingsTestTags.chainMemberProblem(member.memberId),
        )
        member.licence?.let { licence ->
            Text(FieldSettingsUserFacingText.licenceLine(licence.licenceName, licence.attribution), style = MaterialTheme.typography.bodySmall)
            licence.distributionCaveat?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
        }
        ModelActions(member, onIntent)
    }
}

@Composable
private fun ModelActions(member: FieldSettingsModelMemberRow, onIntent: (FieldSettingsIntent) -> Unit) {
    if (member.availableActions.isEmpty()) return
    Row(horizontalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
        FieldModelAction.entries.filter { it in member.availableActions }.forEach { action ->
            val modifier = Modifier.heightIn(min = FieldSpacing.minimumTouchTarget).testTag(FieldSettingsTestTags.modelAction(member.memberId, action))
            when (action) {
                FieldModelAction.DOWNLOAD -> OutlinedButton(onClick = { onIntent(FieldSettingsIntent.StartModelDownload(member.memberId)) }, modifier = modifier) {
                    Text(FieldSettingsUserFacingText.DOWNLOAD)
                }
                FieldModelAction.CANCEL_DOWNLOAD -> TextButton(onClick = { onIntent(FieldSettingsIntent.CancelModelDownload(member.memberId)) }, modifier = modifier) {
                    Text(FieldSettingsUserFacingText.CANCEL_DOWNLOAD)
                }
                FieldModelAction.DELETE -> TextButton(onClick = { onIntent(FieldSettingsIntent.DeleteModel(member.memberId)) }, modifier = modifier) {
                    Text(FieldSettingsUserFacingText.DELETE_DOWNLOAD)
                }
            }
        }
    }
}

private const val PERCENT = 100.0
