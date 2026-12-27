package com.minimappr.field.ui.settings

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import com.minimappr.field.ui.components.FieldButton
import com.minimappr.field.ui.components.FieldButtonRole
import com.minimappr.field.ui.components.FieldCard
import com.minimappr.field.ui.components.FieldSectionHeader
import com.minimappr.field.ui.components.FieldStatusChip
import com.minimappr.field.ui.theme.FieldSpacing
import com.minimappr.field.ui.theme.FieldStatusTone
import kotlin.math.roundToInt

@Composable
internal fun FieldSettingsSoundCategoriesSection(
    state: FieldSettingsSoundCategoriesSectionState,
    onIntent: (FieldSettingsIntent) -> Unit,
    /** On the screen Start opens: every choice in view, so no title, threshold or licence, and a model only while it is not ready. */
    forChoosingOnly: Boolean = false,
) {
    Column(modifier = Modifier.testTag(FieldSettingsTestTags.SECTION_SOUND_CATEGORIES), verticalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
        val aboutTheModels = FieldSettingsUserFacingText.soundsAndModelsOnThisPhone(state.totalBytesUsedOnDeviceText)
        if (forChoosingOnly) {
            Text(aboutTheModels, style = MaterialTheme.typography.bodyMedium)
        } else {
            FieldSectionHeader(title = FieldSettingsUserFacingText.SOUND_CATEGORIES_SECTION, supportingText = aboutTheModels)
        }
        if (state.readOnly) FieldSettingsSetByHostChip(FieldSettingsTestTags.SOUND_CATEGORIES_SET_BY_HOST)
        if (state.editsApplyNextSession) FieldSettingsAppliesNextSessionChip(FieldSettingsTestTags.SOUND_CATEGORIES_APPLY_NEXT_SESSION)
        if (state.waitingForHostSettings) {
            Text(
                FieldSettingsUserFacingText.WAITING_FOR_HOST_MODELS,
                style = MaterialTheme.typography.bodyMedium,
                modifier = Modifier.testTag(FieldSettingsTestTags.SOUND_CATEGORIES_WAITING_FOR_HOST),
            )
        }
        state.chainProblem?.let { FieldSettingsInlineProblem(it, FieldSettingsTestTags.MODELS_CHAIN_PROBLEM) }
        state.selectionProblem?.let { FieldSettingsInlineProblem(it, FieldSettingsTestTags.SOUND_CATEGORIES_SELECTION_PROBLEM) }
        state.categories.forEach { category -> SoundCategoryCard(category, onIntent, forChoosingOnly) }
    }
}

@Composable
private fun SoundCategoryCard(category: FieldSettingsSoundCategoryRow, onIntent: (FieldSettingsIntent) -> Unit, forChoosingOnly: Boolean) {
    FieldCard(testTag = FieldSettingsTestTags.soundCategory(category.category)) {
        FieldSettingsSwitchRow(
            label = category.title,
            checked = category.switchedOn,
            enabled = category.switchEditable,
            testTag = FieldSettingsTestTags.soundCategorySwitch(category.category),
            onCheckedChange = { onIntent(FieldSettingsIntent.SetSoundCategoryEnabled(category.category, it)) },
            supportingText = category.supportingText,
        )
        // Models only matter for a category that runs: an off category stays one line.
        if (!category.switchedOn) return@FieldCard
        category.members.filter { !forChoosingOnly || it.stateLabel.tone != FieldStatusTone.OK }.forEach { member ->
            HorizontalDivider()
            ModelMemberDetails(member, onIntent, withThresholdAndLicence = !forChoosingOnly)
        }
    }
}

@Composable
private fun ModelMemberDetails(member: FieldSettingsModelMemberRow, onIntent: (FieldSettingsIntent) -> Unit, withThresholdAndLicence: Boolean) {
    Column(modifier = Modifier.testTag(FieldSettingsTestTags.modelMember(member.memberId)), verticalArrangement = Arrangement.spacedBy(FieldSpacing.extraSmall)) {
        Text(
            member.displayName + " · " + if (member.runsWithSelectedCategories) FieldSettingsUserFacingText.MODEL_RUNS else FieldSettingsUserFacingText.MODEL_DOES_NOT_RUN,
            style = MaterialTheme.typography.titleSmall,
        )
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
            FieldStatusChip(member.stateLabel.text, member.stateLabel.tone, testTag = FieldSettingsTestTags.modelMemberState(member.memberId))
            member.sizeText?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
        }
        member.sourceText?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
        if (withThresholdAndLicence) ThresholdAndLicence(member, onIntent)
        ModelActions(member, onIntent)
    }
}

@Composable
private fun ThresholdAndLicence(member: FieldSettingsModelMemberRow, onIntent: (FieldSettingsIntent) -> Unit) {
    Column(verticalArrangement = Arrangement.spacedBy(FieldSpacing.extraSmall)) {
        FieldSettingsSliderRow(
            label = FieldSettingsUserFacingText.CONFIDENCE_THRESHOLD,
            value = member.minimumConfidence,
            range = member.thresholdRange,
            valueText = { "${(it * PERCENT).roundToInt()}%" },
            enabled = member.thresholdEditable,
            testTag = FieldSettingsTestTags.modelMemberThreshold(member.memberId),
            onValueCommitted = { onIntent(FieldSettingsIntent.SetMemberMinimumConfidence(member.memberId, it)) },
            problem = member.problem,
            problemTestTag = FieldSettingsTestTags.chainMemberProblem(member.memberId),
        )
        member.licence?.let { licence ->
            Text(FieldSettingsUserFacingText.licenceLine(licence.licenceName, licence.attribution), style = MaterialTheme.typography.bodySmall)
            licence.distributionCaveat?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
        }
    }
}

@Composable
private fun ModelActions(member: FieldSettingsModelMemberRow, onIntent: (FieldSettingsIntent) -> Unit) {
    if (member.availableActions.isEmpty()) return
    Row(horizontalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
        FieldModelAction.entries.filter { it in member.availableActions }.forEach { action ->
            val (label, role, intent) = when (action) {
                FieldModelAction.DOWNLOAD ->
                    Triple(FieldSettingsUserFacingText.DOWNLOAD, FieldButtonRole.SECONDARY, FieldSettingsIntent.StartModelDownload(member.memberId))
                FieldModelAction.CANCEL_DOWNLOAD ->
                    Triple(FieldSettingsUserFacingText.CANCEL_DOWNLOAD, FieldButtonRole.MINOR, FieldSettingsIntent.CancelModelDownload(member.memberId))
                FieldModelAction.DELETE ->
                    Triple(FieldSettingsUserFacingText.DELETE_DOWNLOAD, FieldButtonRole.DESTRUCTIVE, FieldSettingsIntent.DeleteModel(member.memberId))
            }
            FieldButton(label, role, onClick = { onIntent(intent) }, modifier = Modifier.testTag(FieldSettingsTestTags.modelAction(member.memberId, action)))
        }
    }
}

private const val PERCENT = 100.0
