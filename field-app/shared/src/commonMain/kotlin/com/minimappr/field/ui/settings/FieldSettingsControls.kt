package com.minimappr.field.ui.settings

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.toggleable
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.Role
import com.minimappr.field.ui.components.FieldButton
import com.minimappr.field.ui.components.FieldButtonRole
import com.minimappr.field.ui.components.FieldStatusChip
import com.minimappr.field.ui.theme.FieldSpacing
import com.minimappr.field.ui.theme.FieldStatusTone
import kotlin.math.roundToLong

/** Snaps a slider position to the range's step grid (Compose reports in-between values while dragging). */
internal fun FieldSettingsSliderRange.snap(value: Double): Double {
    val steps = ((value - minimum) / step).roundToLong()
    return (minimum + steps * step).coerceIn(minimum, maximum)
}

/**
 * Labelled slider that commits once, when the drag ends, so a drag is one
 * store write and one validation, not one per frame.
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun FieldSettingsSliderRow(
    label: String,
    value: Double,
    range: FieldSettingsSliderRange,
    valueText: (Double) -> String,
    enabled: Boolean,
    testTag: String,
    onValueCommitted: (Double) -> Unit,
    problem: String? = null,
    problemTestTag: String = "",
) {
    var dragValue by remember(value) { mutableFloatStateOf(value.toFloat()) }
    Column(modifier = Modifier.fillMaxWidth()) {
        // With large text the value goes under a label that needs the line for itself.
        FlowRow(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, itemVerticalAlignment = Alignment.CenterVertically) {
            Text(label, style = MaterialTheme.typography.bodyLarge)
            Text(valueText(range.snap(dragValue.toDouble())), style = MaterialTheme.typography.bodyMedium)
        }
        Slider(
            value = dragValue,
            onValueChange = { dragValue = it },
            onValueChangeFinished = { onValueCommitted(range.snap(dragValue.toDouble())) },
            valueRange = range.minimum.toFloat()..range.maximum.toFloat(),
            steps = range.interiorStepCount,
            enabled = enabled,
            modifier = Modifier.fillMaxWidth().testTag(testTag),
        )
        problem?.let { FieldSettingsInlineProblem(it, problemTestTag) }
    }
}

@Composable
internal fun FieldSettingsSwitchRow(
    label: String,
    checked: Boolean,
    enabled: Boolean,
    testTag: String,
    onCheckedChange: (Boolean) -> Unit,
    supportingText: String? = null,
) {
    // Whole row toggles (48 dp target); the Switch itself has no click handler so TalkBack reads one control.
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = FieldSpacing.minimumTouchTarget)
            .toggleable(value = checked, enabled = enabled, role = Role.Switch, onValueChange = onCheckedChange)
            .testTag(testTag),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(FieldSpacing.medium),
    ) {
        Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(FieldSpacing.headingToDescription)) {
            Text(label, style = MaterialTheme.typography.bodyLarge)
            supportingText?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
        }
        Switch(checked = checked, onCheckedChange = null, enabled = enabled)
    }
}

/** One radio row of a single-choice group (schedule mode, waveform kind). */
@Composable
internal fun FieldSettingsRadioRow(
    label: String,
    selected: Boolean,
    enabled: Boolean,
    testTag: String,
    onSelect: () -> Unit,
    supportingText: String? = null,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = FieldSpacing.minimumTouchTarget)
            .selectable(selected = selected, enabled = enabled, role = Role.RadioButton, onClick = onSelect)
            .testTag(testTag),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(FieldSpacing.small),
    ) {
        RadioButton(selected = selected, onClick = null, enabled = enabled)
        Column(verticalArrangement = Arrangement.spacedBy(FieldSpacing.headingToDescription)) {
            Text(label, style = MaterialTheme.typography.bodyLarge)
            supportingText?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
        }
    }
}

@Composable
internal fun FieldSettingsInlineProblem(text: String, testTag: String) {
    Text(text, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error, modifier = Modifier.testTag(testTag))
}

/** Marks session-wide values a host or solo phone edits mid-session: the running session keeps its own. */
@Composable
internal fun FieldSettingsAppliesNextSessionChip(testTag: String) {
    FieldStatusChip(label = FieldSettingsUserFacingText.APPLIES_NEXT_SESSION, tone = FieldStatusTone.NEUTRAL, testTag = testTag)
}

/** Marks session-wide values in a joined session. */
@Composable
internal fun FieldSettingsSetByHostChip(testTag: String) {
    FieldStatusChip(label = FieldSettingsUserFacingText.SET_BY_HOST, tone = FieldStatusTone.NEUTRAL, testTag = testTag)
}

@Composable
internal fun FieldSettingsAdvancedToggle(expanded: Boolean, testTag: String, onToggle: (Boolean) -> Unit) {
    FieldButton(
        if (expanded) FieldSettingsUserFacingText.ADVANCED_HIDE else FieldSettingsUserFacingText.ADVANCED_SHOW,
        FieldButtonRole.MINOR, onClick = { onToggle(!expanded) }, modifier = Modifier.testTag(testTag),
    )
}

/** Plain one-decimal text without `String.format` (not in common Kotlin). */
internal fun formatOneDecimal(value: Double): String {
    val tenths = (value * TENTHS_PER_UNIT).roundToLong()
    val sign = if (tenths < 0) "-" else ""
    val absoluteTenths = kotlin.math.abs(tenths)
    return "$sign${absoluteTenths / TENTHS_PER_UNIT.toLong()}.${absoluteTenths % TENTHS_PER_UNIT.toLong()}"
}

private const val TENTHS_PER_UNIT = 10.0
