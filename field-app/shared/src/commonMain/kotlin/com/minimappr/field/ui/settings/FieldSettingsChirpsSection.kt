package com.minimappr.field.ui.settings

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.RangeSlider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import com.minimappr.field.ffi.FieldChirpScheduleMode
import com.minimappr.field.ffi.FieldChirpWaveformKind
import com.minimappr.field.settings.FieldSettingField
import com.minimappr.field.ui.NO_BREAK_SPACE
import com.minimappr.field.ui.components.FieldCard
import com.minimappr.field.ui.components.FieldSectionHeader
import com.minimappr.field.ui.theme.FieldSpacing
import kotlin.math.roundToLong

@Composable
internal fun FieldSettingsChirpsSection(state: FieldSettingsChirpsSectionState, onIntent: (FieldSettingsIntent) -> Unit) {
    val sessionEditable = !state.sessionValuesReadOnly
    Column(modifier = Modifier.testTag(FieldSettingsTestTags.SECTION_CHIRPS)) {
        FieldSectionHeader(
            title = FieldSettingsUserFacingText.CHIRPS_SECTION,
            supportingText = FieldSettingsUserFacingText.CHIRPS_SUPPORTING,
            testTag = "${FieldSettingsTestTags.SECTION_CHIRPS}-header",
        )
        FieldCard {
            if (state.sessionValuesReadOnly) FieldSettingsSetByHostChip(FieldSettingsTestTags.CHIRPS_SET_BY_HOST)
            if (state.sessionEditsApplyNextSession) FieldSettingsAppliesNextSessionChip(FieldSettingsTestTags.CHIRPS_APPLY_NEXT_SESSION)
            if (state.waitingForHostSettings) {
                Text(
                    FieldSettingsUserFacingText.WAITING_FOR_HOST_CHIRPS,
                    style = MaterialTheme.typography.bodyMedium,
                    modifier = Modifier.testTag(FieldSettingsTestTags.CHIRPS_WAITING_FOR_HOST),
                )
            } else {
                SessionWideChirpControls(state, sessionEditable, onIntent)
            }
            // Volume is this phone's speaker level, so it stays editable in a joined session.
            FieldSettingsSliderRow(
                label = FieldSettingsUserFacingText.VOLUME,
                value = state.chirpPeakDbfs,
                range = state.chirpPeakRangeDbfs,
                valueText = { "${it.roundToLong()}${NO_BREAK_SPACE}dBFS peak" },
                enabled = true,
                testTag = FieldSettingsTestTags.CHIRP_PEAK_SLIDER,
                onValueCommitted = { onIntent(FieldSettingsIntent.SetChirpPeakDbfs(it)) },
                problem = state.problemFor(FieldSettingField.CHIRP_PEAK_DBFS),
                problemTestTag = FieldSettingsTestTags.settingProblem(FieldSettingField.CHIRP_PEAK_DBFS),
            )
            if (!state.waitingForHostSettings) {
                FieldSettingsAdvancedToggle(state.advancedExpanded, FieldSettingsTestTags.CHIRP_ADVANCED_TOGGLE) {
                    onIntent(FieldSettingsIntent.SetChirpAdvancedExpanded(it))
                }
                if (state.advancedExpanded) AdvancedChirpControls(state, sessionEditable, onIntent)
            }
        }
    }
}

@Composable
private fun SessionWideChirpControls(state: FieldSettingsChirpsSectionState, editable: Boolean, onIntent: (FieldSettingsIntent) -> Unit) {
    Text(FieldSettingsUserFacingText.SCHEDULE, style = MaterialTheme.typography.titleSmall)
    FieldSettingsRadioRow(
        label = FieldSettingsUserFacingText.SILENT_UNTIL_NEEDED,
        supportingText = FieldSettingsUserFacingText.SILENT_UNTIL_NEEDED_SUPPORTING,
        selected = state.scheduleMode == FieldChirpScheduleMode.SILENT_UNTIL_NEEDED,
        enabled = editable,
        testTag = FieldSettingsTestTags.scheduleModeChoice(FieldChirpScheduleMode.SILENT_UNTIL_NEEDED),
        onSelect = { onIntent(FieldSettingsIntent.SetScheduleMode(FieldChirpScheduleMode.SILENT_UNTIL_NEEDED)) },
    )
    FieldSettingsRadioRow(
        label = FieldSettingsUserFacingText.PERIODIC,
        supportingText = FieldSettingsUserFacingText.PERIODIC_SUPPORTING,
        selected = state.scheduleMode == FieldChirpScheduleMode.PERIODIC,
        enabled = editable,
        testTag = FieldSettingsTestTags.scheduleModeChoice(FieldChirpScheduleMode.PERIODIC),
        onSelect = { onIntent(FieldSettingsIntent.SetScheduleMode(FieldChirpScheduleMode.PERIODIC)) },
    )
    state.problemFor(FieldSettingField.SCHEDULE_MODE)?.let {
        FieldSettingsInlineProblem(it, FieldSettingsTestTags.settingProblem(FieldSettingField.SCHEDULE_MODE))
    }
    if (state.scheduleMode == FieldChirpScheduleMode.PERIODIC) {
        FieldSettingsSliderRow(
            label = FieldSettingsUserFacingText.ROUND_INTERVAL,
            value = state.periodicRoundIntervalMs.toDouble(),
            range = state.periodicRoundIntervalRangeMs,
            valueText = { "${(it / MILLISECONDS_PER_SECOND).roundToLong()}${NO_BREAK_SPACE}s" },
            enabled = editable,
            testTag = FieldSettingsTestTags.ROUND_INTERVAL_SLIDER,
            onValueCommitted = { onIntent(FieldSettingsIntent.SetPeriodicRoundIntervalMs(it.roundToLong())) },
            problem = state.problemFor(FieldSettingField.PERIODIC_ROUND_INTERVAL_MS),
            problemTestTag = FieldSettingsTestTags.settingProblem(FieldSettingField.PERIODIC_ROUND_INTERVAL_MS),
        )
    }
    FieldSettingsSliderRow(
        label = FieldSettingsUserFacingText.AIR_TEMPERATURE,
        value = state.airTemperatureC,
        range = state.airTemperatureRangeC,
        valueText = { "${it.roundToLong()}${NO_BREAK_SPACE}°C" },
        enabled = editable,
        testTag = FieldSettingsTestTags.AIR_TEMPERATURE_SLIDER,
        onValueCommitted = { onIntent(FieldSettingsIntent.SetAirTemperatureC(it)) },
        problem = state.problemFor(FieldSettingField.AIR_TEMPERATURE_C),
        problemTestTag = FieldSettingsTestTags.settingProblem(FieldSettingField.AIR_TEMPERATURE_C),
    )
    // The rest of the slot timing has no control yet; surface its violations rather than hide them.
    listOf(FieldSettingField.SLOT_DURATION_MS, FieldSettingField.SCHEDULE_LEAD_TIME_MS).forEach { field ->
        state.problemFor(field)?.let { FieldSettingsInlineProblem(it, FieldSettingsTestTags.settingProblem(field)) }
    }
}

@Composable
private fun AdvancedChirpControls(state: FieldSettingsChirpsSectionState, editable: Boolean, onIntent: (FieldSettingsIntent) -> Unit) {
    val range = state.bandRangeHz
    var dragBand by remember(state.bandLowHz, state.bandHighHz) { mutableStateOf(state.bandLowHz.toFloat()..state.bandHighHz.toFloat()) }
    Column(modifier = Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(FieldSettingsUserFacingText.BAND, style = MaterialTheme.typography.bodyLarge, modifier = Modifier.weight(1f))
            Text(
                "${formatOneDecimal(range.snap(dragBand.start.toDouble()) / HERTZ_PER_KILOHERTZ)}–" +
                    "${formatOneDecimal(range.snap(dragBand.endInclusive.toDouble()) / HERTZ_PER_KILOHERTZ)}${NO_BREAK_SPACE}kHz",
                style = MaterialTheme.typography.bodyMedium,
            )
        }
        RangeSlider(
            value = dragBand,
            onValueChange = { dragBand = it },
            onValueChangeFinished = {
                onIntent(FieldSettingsIntent.SetChirpBand(range.snap(dragBand.start.toDouble()), range.snap(dragBand.endInclusive.toDouble())))
            },
            valueRange = range.minimum.toFloat()..range.maximum.toFloat(),
            steps = range.interiorStepCount,
            enabled = editable,
            modifier = Modifier.fillMaxWidth().testTag(FieldSettingsTestTags.CHIRP_BAND_SLIDER),
        )
        state.problemFor(FieldSettingField.WAVEFORM_BAND)?.let {
            FieldSettingsInlineProblem(it, FieldSettingsTestTags.settingProblem(FieldSettingField.WAVEFORM_BAND))
        }
        Text(FieldSettingsUserFacingText.WAVEFORM, style = MaterialTheme.typography.titleSmall)
        FieldChirpWaveformKind.entries.forEach { kind ->
            FieldSettingsRadioRow(
                label = waveformKindLabel(kind),
                selected = state.waveformKind == kind,
                enabled = editable,
                testTag = FieldSettingsTestTags.waveformKindChoice(kind),
                onSelect = { onIntent(FieldSettingsIntent.SetWaveformKind(kind)) },
            )
        }
        state.problemFor(FieldSettingField.WAVEFORM_DURATION)?.let {
            FieldSettingsInlineProblem(it, FieldSettingsTestTags.settingProblem(FieldSettingField.WAVEFORM_DURATION))
        }
    }
}

internal fun waveformKindLabel(kind: FieldChirpWaveformKind): String = when (kind) {
    FieldChirpWaveformKind.UP_DOWN_HYPERBOLIC -> FieldSettingsUserFacingText.WAVEFORM_UP_DOWN_HYPERBOLIC
    FieldChirpWaveformKind.HYPERBOLIC_FM -> FieldSettingsUserFacingText.WAVEFORM_HYPERBOLIC
    FieldChirpWaveformKind.LINEAR_FM -> FieldSettingsUserFacingText.WAVEFORM_LINEAR
}

private fun FieldSettingsChirpsSectionState.problemFor(field: FieldSettingField): String? =
    problems[FieldSettingsInlineProblemKey.Setting(field)]

private const val MILLISECONDS_PER_SECOND = 1_000.0
private const val HERTZ_PER_KILOHERTZ = 1_000.0
