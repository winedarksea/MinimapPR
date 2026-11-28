package com.minimappr.field.ui.start

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.TextFieldValue
import com.minimappr.field.session.entry.JoinTarget
import com.minimappr.field.ui.components.FieldCard
import com.minimappr.field.ui.components.FieldEmptyState
import com.minimappr.field.ui.components.FieldSectionHeader
import com.minimappr.field.ui.theme.FieldSpacing

/** Join screen copy. */
object JoinScreenCopy {
    const val TITLE = "Join a session"
    const val NEARBY_HEADER = "Sessions on this Wi-Fi"
    const val NEARBY_SUPPORTING = "Tap one to join."
    const val CODE_HEADER = "Enter a code"
    const val CODE_SUPPORTING = "For a session hosted over cellular. The host's screen shows the code."
    const val CODE_LABEL = "Join code"
    const val CODE_SUBMIT = "Join with code"
    const val ADVANCED_SHOW = "Advanced"
    const val ADVANCED_HIDE = "Hide advanced"
    const val ADDRESS_LABEL = "Enter address"
    const val ADDRESS_SUPPORTING = "If the session doesn't appear above (some networks block discovery), type the host's IP address and port."
    const val ADDRESS_SUBMIT = "Join address"
}

/**
 * Live list of Wi-Fi sessions (one tap joins), then "Enter a code" for a
 * cellular session, then "Enter address" under Advanced for networks that
 * block discovery.
 */
@Composable
fun JoinScreen(
    rows: List<JoinSessionRow>,
    onJoin: (JoinTarget) -> Unit,
    onBack: () -> Unit,
    modifier: Modifier = Modifier,
    configuration: StartFlowConfiguration = StartFlowConfiguration(),
) {
    StartFlowScaffold(
        title = JoinScreenCopy.TITLE,
        screenTestTag = StartFlowTestTags.JOIN_SCREEN,
        modifier = modifier,
        backButton = StartFlowBackButton(onBack, StartFlowTestTags.JOIN_BACK),
    ) {
        FieldSectionHeader(JoinScreenCopy.NEARBY_HEADER, supportingText = JoinScreenCopy.NEARBY_SUPPORTING.takeIf { rows.isNotEmpty() })
        if (rows.isEmpty()) {
            FieldEmptyState(JoinEmptyStateText.TITLE, JoinEmptyStateText.MESSAGE, testTag = StartFlowTestTags.JOIN_EMPTY)
        }
        rows.forEach { row -> JoinSessionRowCard(row) { onJoin(row.session.joinTarget) } }
        JoinCodeSection(configuration, onJoin)
        JoinAddressSection(configuration, onJoin)
    }
}

@Composable
private fun JoinSessionRowCard(row: JoinSessionRow, onClick: () -> Unit) {
    FieldCard(onClick = onClick, enabled = row.canJoin, testTag = StartFlowTestTags.joinRow(row.stableId)) {
        val titleColor = if (row.canJoin) MaterialTheme.colorScheme.onSurface else MaterialTheme.colorScheme.onSurfaceVariant
        Text(row.title, style = MaterialTheme.typography.titleMedium, color = titleColor)
        val details = listOfNotNull(row.phoneCountText, row.blockedReason).joinToString(" · ")
        if (details.isNotEmpty()) {
            Text(details, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
private fun JoinCodeSection(configuration: StartFlowConfiguration, onJoin: (JoinTarget) -> Unit) {
    val formatter = remember(configuration) { JoinCodeInputFormatter(configuration) }
    var typedCode by rememberSaveable { mutableStateOf("") }
    val displayed = formatter.display(typedCode)
    val submit = { if (formatter.isComplete(typedCode)) onJoin(JoinTarget.Code(displayed)) }
    FieldSectionHeader(JoinScreenCopy.CODE_HEADER, supportingText = JoinScreenCopy.CODE_SUPPORTING)
    OutlinedTextField(
        // The cursor stays at the end because the formatter may insert the separator.
        value = TextFieldValue(displayed, selection = TextRange(displayed.length)),
        onValueChange = { typedCode = formatter.compact(it.text) },
        label = { Text(JoinScreenCopy.CODE_LABEL) },
        placeholder = { Text(configuration.joinCodeExample) },
        singleLine = true,
        textStyle = MaterialTheme.typography.titleLarge.copy(fontFamily = FontFamily.Monospace),
        keyboardOptions = KeyboardOptions(capitalization = KeyboardCapitalization.Characters, keyboardType = KeyboardType.Ascii, imeAction = ImeAction.Go),
        keyboardActions = KeyboardActions(onGo = { submit() }),
        modifier = Modifier.fillMaxWidth().testTag(StartFlowTestTags.JOIN_CODE_INPUT),
    )
    FilledTonalButton(
        onClick = submit,
        enabled = formatter.isComplete(typedCode),
        modifier = Modifier.fillMaxWidth().heightIn(min = FieldSpacing.minimumTouchTarget).testTag(StartFlowTestTags.JOIN_CODE_SUBMIT),
    ) { Text(JoinScreenCopy.CODE_SUBMIT) }
}

@Composable
private fun JoinAddressSection(configuration: StartFlowConfiguration, onJoin: (JoinTarget) -> Unit) {
    var showAdvanced by rememberSaveable { mutableStateOf(false) }
    var typedAddress by rememberSaveable { mutableStateOf("") }
    TextButton(
        onClick = { showAdvanced = !showAdvanced },
        modifier = Modifier.heightIn(min = FieldSpacing.minimumTouchTarget).testTag(StartFlowTestTags.JOIN_ADVANCED_TOGGLE),
    ) { Text(if (showAdvanced) JoinScreenCopy.ADVANCED_HIDE else JoinScreenCopy.ADVANCED_SHOW) }
    if (!showAdvanced) return
    val trimmedAddress = typedAddress.trim()
    val submit = { if (trimmedAddress.isNotEmpty()) onJoin(JoinTarget.Address(trimmedAddress)) }
    Column(verticalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
        OutlinedTextField(
            value = typedAddress,
            onValueChange = { typedAddress = it },
            label = { Text(JoinScreenCopy.ADDRESS_LABEL) },
            placeholder = { Text(configuration.joinAddressExample) },
            supportingText = { Text(JoinScreenCopy.ADDRESS_SUPPORTING) },
            singleLine = true,
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri, imeAction = ImeAction.Go),
            keyboardActions = KeyboardActions(onGo = { submit() }),
            modifier = Modifier.fillMaxWidth().testTag(StartFlowTestTags.JOIN_ADDRESS_INPUT),
        )
        OutlinedButton(
            onClick = submit,
            enabled = trimmedAddress.isNotEmpty(),
            modifier = Modifier.fillMaxWidth().heightIn(min = FieldSpacing.minimumTouchTarget).testTag(StartFlowTestTags.JOIN_ADDRESS_SUBMIT),
        ) { Text(JoinScreenCopy.ADDRESS_SUBMIT) }
    }
}
