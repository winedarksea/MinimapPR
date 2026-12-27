package com.minimappr.field.ui.start

import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import com.minimappr.field.settings.FieldSettingsUpdateResult
import com.minimappr.field.settings.FieldUserSettingsStore
import com.minimappr.field.settings.updateDevicePreferences
import com.minimappr.field.ui.components.FieldButton
import com.minimappr.field.ui.components.FieldButtonRole
import com.minimappr.field.ui.components.FieldScreenScaffold
import com.minimappr.field.ui.components.FieldTopBarBack
import kotlinx.coroutines.launch

/** Relay address on its own screen, reached from Host and Join; returns there once saved. */
@Composable
internal fun RelaySetupDestination(settingsStore: FieldUserSettingsStore, onDone: () -> Unit) {
    val scope = rememberCoroutineScope()
    var saveProblem by remember { mutableStateOf<String?>(null) }
    RelaySetupScreen(
        savedAddress = settingsStore.settings.value.device.relayUrl.orEmpty(),
        saveProblem = saveProblem,
        onSave = { address ->
            scope.launch {
                when (val result = settingsStore.updateDevicePreferences { it.copy(relayUrl = address) }) {
                    is FieldSettingsUpdateResult.Applied -> onDone()
                    is FieldSettingsUpdateResult.Rejected ->
                        saveProblem = "${RelaySetupCopy.NOT_SAVED} ${result.violations.joinToString("; ") { it.detail }}"
                }
            }
        },
        onBack = onDone,
    )
}

@Composable
fun RelaySetupScreen(savedAddress: String, saveProblem: String?, onSave: (String) -> Unit, onBack: () -> Unit, modifier: Modifier = Modifier) {
    var typedAddress by rememberSaveable { mutableStateOf(savedAddress) }
    var saveWasTried by rememberSaveable { mutableStateOf(false) }
    val shownProblem = relayAddressProblem(typedAddress).takeIf { saveWasTried } ?: saveProblem
    val save = {
        saveWasTried = true
        if (relayAddressProblem(typedAddress) == null) onSave(typedAddress.trim())
    }
    FieldScreenScaffold(
        title = RelaySetupCopy.TITLE,
        screenTestTag = StartFlowTestTags.RELAY_SETUP_SCREEN,
        modifier = modifier,
        back = FieldTopBarBack(onBack, StartFlowTestTags.RELAY_SETUP_BACK),
    ) {
        Text(RelaySetupCopy.EXPLANATION, style = MaterialTheme.typography.bodyLarge)
        OutlinedTextField(
            value = typedAddress,
            onValueChange = { typedAddress = it },
            label = { Text(RelaySetupCopy.ADDRESS_LABEL) },
            placeholder = { Text(RelaySetupCopy.ADDRESS_EXAMPLE) },
            supportingText = shownProblem?.let { { Text(it) } },
            isError = shownProblem != null,
            singleLine = true,
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri, imeAction = ImeAction.Done),
            keyboardActions = KeyboardActions(onDone = { save() }),
            modifier = Modifier.fillMaxWidth().testTag(StartFlowTestTags.RELAY_SETUP_ADDRESS),
        )
        FieldButton(
            RelaySetupCopy.SAVE, FieldButtonRole.MAIN, save,
            modifier = Modifier.fillMaxWidth().testTag(StartFlowTestTags.RELAY_SETUP_SAVE),
            enabled = typedAddress.isNotBlank(),
        )
        Text(RelaySetupCopy.WIFI_ALTERNATIVE, style = MaterialTheme.typography.bodyMedium)
    }
}
