package com.minimappr.field.ui.settings

import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import com.minimappr.field.settings.FieldSettingField
import com.minimappr.field.ui.components.FieldCard
import com.minimappr.field.ui.components.FieldSectionHeader

@Composable
internal fun FieldSettingsPhoneSection(state: FieldSettingsPhoneSectionState, onIntent: (FieldSettingsIntent) -> Unit) {
    Column(modifier = Modifier.testTag(FieldSettingsTestTags.SECTION_PHONE)) {
        FieldSectionHeader(title = "This phone", testTag = "${FieldSettingsTestTags.SECTION_PHONE}-header")
        FieldCard {
            OutlinedTextField(
                value = state.phoneNameText,
                onValueChange = { onIntent(FieldSettingsIntent.EditPhoneName(it)) },
                label = { Text("Phone name") },
                supportingText = {
                    Text(state.phoneNameProblem ?: "Shown to other phones. ${state.phoneNameText.length}/${state.phoneNameMaximumCharacters}")
                },
                isError = state.phoneNameProblem != null,
                singleLine = true,
                keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done),
                keyboardActions = KeyboardActions(onDone = { onIntent(FieldSettingsIntent.CommitPhoneName) }),
                modifier = Modifier
                    .fillMaxWidth()
                    .commitOnFocusLoss { onIntent(FieldSettingsIntent.CommitPhoneName) }
                    .testTag(FieldSettingsTestTags.PHONE_NAME_FIELD),
            )
        }
    }
}

@Composable
internal fun FieldSettingsConnectionSection(state: FieldSettingsConnectionSectionState, onIntent: (FieldSettingsIntent) -> Unit) {
    Column(modifier = Modifier.testTag(FieldSettingsTestTags.SECTION_CONNECTION)) {
        FieldSectionHeader(title = "Connection", testTag = "${FieldSettingsTestTags.SECTION_CONNECTION}-header")
        FieldCard {
            FieldSettingsSwitchRow(
                label = "Download models on mobile data",
                supportingText = "Off: model downloads wait for Wi-Fi",
                checked = state.allowModelDownloadOnMobileData,
                enabled = true,
                testTag = FieldSettingsTestTags.ALLOW_MOBILE_DATA_SWITCH,
                onCheckedChange = { onIntent(FieldSettingsIntent.SetAllowModelDownloadOnMobileData(it)) },
            )
            FieldSettingsAdvancedToggle(state.advancedExpanded, FieldSettingsTestTags.CONNECTION_ADVANCED_TOGGLE) {
                onIntent(FieldSettingsIntent.SetConnectionAdvancedExpanded(it))
            }
            if (state.advancedExpanded) {
                OutlinedTextField(
                    value = state.relayAddressText,
                    onValueChange = { onIntent(FieldSettingsIntent.EditRelayAddress(it)) },
                    label = { Text("Relay address (cellular sessions)") },
                    placeholder = { Text("Built-in relay") },
                    supportingText = { Text(state.relayAddressProblem ?: "Leave empty for the built-in relay") },
                    isError = state.relayAddressProblem != null,
                    singleLine = true,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri, imeAction = ImeAction.Done),
                    keyboardActions = KeyboardActions(onDone = { onIntent(FieldSettingsIntent.CommitRelayAddress) }),
                    modifier = Modifier
                        .fillMaxWidth()
                        .commitOnFocusLoss { onIntent(FieldSettingsIntent.CommitRelayAddress) }
                        .testTag(FieldSettingsTestTags.RELAY_ADDRESS_FIELD),
                )
                state.relayAddressProblem?.let { FieldSettingsInlineProblem(it, FieldSettingsTestTags.settingProblem(FieldSettingField.RELAY_URL)) }
            }
        }
    }
}

/** Saves a text field when focus leaves it, so leaving the screen without pressing Done still keeps the edit. */
@Composable
private fun Modifier.commitOnFocusLoss(onCommit: () -> Unit): Modifier {
    // Remembered so typing (which recomposes) does not forget that the field had focus.
    val focusMemory = remember { FocusMemory() }
    return onFocusChanged { focusState ->
        if (focusMemory.hadFocus && !focusState.isFocused) onCommit()
        focusMemory.hadFocus = focusState.isFocused
    }
}

private class FocusMemory {
    var hadFocus = false
}
