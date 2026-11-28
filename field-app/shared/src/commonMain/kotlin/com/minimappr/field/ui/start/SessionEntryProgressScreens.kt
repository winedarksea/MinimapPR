package com.minimappr.field.ui.start

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import com.minimappr.field.session.entry.SessionEntryFailure
import com.minimappr.field.session.entry.SessionEntryPreparationStep
import com.minimappr.field.session.entry.SessionTransportKind
import com.minimappr.field.ui.theme.FieldSpacing

/** While the coordinator prepares a host / join: what it is doing, and Cancel. */
@Composable
fun SessionEntryPreparingScreen(
    step: SessionEntryPreparationStep,
    transport: SessionTransportKind?,
    onCancel: () -> Unit,
    modifier: Modifier = Modifier,
) {
    StartFlowScaffold(title = preparingTitle(transport), screenTestTag = StartFlowTestTags.PREPARING_SCREEN, modifier = modifier) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(FieldSpacing.medium)) {
            CircularProgressIndicator()
            Text(step.progressText(), style = MaterialTheme.typography.bodyLarge, modifier = Modifier.testTag(StartFlowTestTags.PREPARING_STEP))
        }
        OutlinedButton(
            onClick = onCancel,
            modifier = Modifier.fillMaxWidth().heightIn(min = FieldSpacing.minimumTouchTarget).testTag(StartFlowTestTags.PREPARING_CANCEL),
        ) { Text(StartFlowCommonText.CANCEL) }
    }
}

/**
 * A failed start: the failure's own explanation (what happened, what to
 * do), Try again (only when the request that failed is known) and Back.
 */
@Composable
fun SessionEntryFailedScreen(
    reason: SessionEntryFailure,
    onRetry: (() -> Unit)?,
    onBack: () -> Unit,
    modifier: Modifier = Modifier,
) {
    StartFlowScaffold(title = SESSION_ENTRY_FAILED_TITLE, screenTestTag = StartFlowTestTags.FAILED_SCREEN, modifier = modifier) {
        Text(reason.userFacingExplanation, style = MaterialTheme.typography.bodyLarge, modifier = Modifier.testTag(StartFlowTestTags.FAILED_REASON))
        onRetry?.let {
            Button(
                onClick = it,
                modifier = Modifier.fillMaxWidth().heightIn(min = FieldSpacing.minimumTouchTarget).testTag(StartFlowTestTags.FAILED_RETRY),
            ) { Text(StartFlowCommonText.TRY_AGAIN) }
        }
        OutlinedButton(
            onClick = onBack,
            modifier = Modifier.fillMaxWidth().heightIn(min = FieldSpacing.minimumTouchTarget).testTag(StartFlowTestTags.FAILED_BACK),
        ) { Text(StartFlowCommonText.FAILED_BACK) }
    }
}
