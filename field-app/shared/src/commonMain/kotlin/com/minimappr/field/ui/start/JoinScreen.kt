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
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.TextFieldValue
import com.minimappr.field.session.entry.JoinTarget
import com.minimappr.field.ui.components.FieldBanner
import com.minimappr.field.ui.components.FieldBannerAction
import com.minimappr.field.ui.components.FieldCard
import com.minimappr.field.ui.components.FieldEmptyState
import com.minimappr.field.ui.components.FieldSectionHeader
import com.minimappr.field.ui.theme.FieldSpacing
import com.minimappr.field.ui.theme.FieldStatusTone

/**
 * Live list of Wi-Fi sessions (one tap joins), then "Enter a code" for a
 * cellular session, then "Enter address" under Advanced for networks that
 * block discovery. [draft] holds the typed text and outlives this screen.
 */
@Composable
fun JoinScreen(
    rows: List<JoinSessionRow>,
    onJoin: (JoinTarget) -> Unit,
    onBack: () -> Unit,
    modifier: Modifier = Modifier,
    configuration: StartFlowConfiguration = StartFlowConfiguration(),
    draft: JoinEntryDraft,
    onDraftChange: (JoinEntryDraft) -> Unit,
    cellularAvailability: CellularJoinAvailability,
    onSetUpRelay: () -> Unit,
    /** The local-network prompt, where Android needs one to list sessions. */
    nearbySessionsPermission: @Composable () -> Unit = {},
) {
    StartFlowScaffold(
        title = JoinScreenCopy.TITLE,
        screenTestTag = StartFlowTestTags.JOIN_SCREEN,
        modifier = modifier,
        backButton = StartFlowBackButton(onBack, StartFlowTestTags.JOIN_BACK),
    ) {
        FieldSectionHeader(JoinScreenCopy.NEARBY_HEADER, supportingText = JoinScreenCopy.NEARBY_SUPPORTING.takeIf { rows.isNotEmpty() })
        nearbySessionsPermission()
        if (rows.isEmpty()) {
            FieldEmptyState(JoinEmptyStateText.TITLE, JoinEmptyStateText.MESSAGE, testTag = StartFlowTestTags.JOIN_EMPTY)
        }
        rows.forEach { row -> JoinSessionRowCard(row) { onJoin(row.session.joinTarget) } }
        FieldSectionHeader(JoinScreenCopy.CODE_HEADER, supportingText = JoinScreenCopy.CODE_SUPPORTING)
        CellularJoinNotice(cellularAvailability, onSetUpRelay)
        JoinCodeEntry(configuration, draft, onDraftChange, canSubmit = cellularAvailability != CellularJoinAvailability.NeedsRelayAddress, onJoin)
        JoinAddressSection(configuration, draft, onDraftChange, onJoin)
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
private fun CellularJoinNotice(availability: CellularJoinAvailability, onSetUpRelay: () -> Unit) {
    val (message, relayAction) = when (availability) {
        CellularJoinAvailability.Available -> return
        CellularJoinAvailability.NeedsRelayAddress -> RelaySetupCopy.NEEDED_BEFORE_CODE to RelaySetupCopy.TITLE
        is CellularJoinAvailability.Doubtful ->
            availability.explanation to RelaySetupCopy.CHANGE_ADDRESS.takeIf { availability.relayAddressMayBeWrong }
    }
    FieldBanner(
        message = message,
        tone = FieldStatusTone.WARNING,
        action = relayAction?.let { FieldBannerAction(it, onSetUpRelay, StartFlowTestTags.JOIN_RELAY_SETUP) },
        testTag = StartFlowTestTags.JOIN_CELLULAR_NOTICE,
    )
}

@Composable
private fun JoinCodeEntry(
    configuration: StartFlowConfiguration,
    draft: JoinEntryDraft,
    onDraftChange: (JoinEntryDraft) -> Unit,
    canSubmit: Boolean,
    onJoin: (JoinTarget) -> Unit,
) {
    val formatter = remember(configuration) { JoinCodeInputFormatter(configuration) }
    val displayed = formatter.display(draft.typedCode)
    val codeCanBeJoined = canSubmit && formatter.isComplete(draft.typedCode)
    val submit = { if (codeCanBeJoined) onJoin(JoinTarget.Code(displayed)) }
    OutlinedTextField(
        // The cursor stays at the end because the formatter may insert the separator.
        value = TextFieldValue(displayed, selection = TextRange(displayed.length)),
        onValueChange = { onDraftChange(draft.copy(typedCode = formatter.compact(it.text))) },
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
        enabled = codeCanBeJoined,
        modifier = Modifier.fillMaxWidth().heightIn(min = FieldSpacing.minimumTouchTarget).testTag(StartFlowTestTags.JOIN_CODE_SUBMIT),
    ) { Text(JoinScreenCopy.CODE_SUBMIT) }
}

@Composable
private fun JoinAddressSection(
    configuration: StartFlowConfiguration,
    draft: JoinEntryDraft,
    onDraftChange: (JoinEntryDraft) -> Unit,
    onJoin: (JoinTarget) -> Unit,
) {
    val showAdvanced = draft.advancedIsShown
    TextButton(
        onClick = { onDraftChange(draft.copy(advancedIsShown = !showAdvanced)) },
        modifier = Modifier.heightIn(min = FieldSpacing.minimumTouchTarget).testTag(StartFlowTestTags.JOIN_ADVANCED_TOGGLE),
    ) { Text(if (showAdvanced) JoinScreenCopy.ADVANCED_HIDE else JoinScreenCopy.ADVANCED_SHOW) }
    if (!showAdvanced) return
    val trimmedAddress = draft.typedAddress.trim()
    val submit = { if (trimmedAddress.isNotEmpty()) onJoin(JoinTarget.Address(trimmedAddress)) }
    Column(verticalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
        OutlinedTextField(
            value = draft.typedAddress,
            onValueChange = { onDraftChange(draft.copy(typedAddress = it)) },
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
