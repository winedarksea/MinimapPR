package com.minimappr.field.ui.start

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import com.minimappr.field.session.entry.SessionEntryFailure
import com.minimappr.field.session.entry.SessionEntryPreparationStep
import com.minimappr.field.session.entry.SessionTransportKind
import com.minimappr.field.ui.components.FieldButton
import com.minimappr.field.ui.components.FieldButtonRole
import com.minimappr.field.ui.components.FieldScreenScaffold
import com.minimappr.field.ui.components.FieldTopBarBack
import com.minimappr.field.ui.components.FieldWholeWordText
import com.minimappr.field.ui.theme.FieldSpacing

/** While the coordinator prepares a host / join: what it is doing, and Cancel. */
@Composable
fun SessionEntryPreparingScreen(
    step: SessionEntryPreparationStep,
    transport: SessionTransportKind?,
    onCancel: () -> Unit,
    modifier: Modifier = Modifier,
) {
    FieldScreenScaffold(
        title = preparingTitle(transport),
        screenTestTag = StartFlowTestTags.PREPARING_SCREEN,
        modifier = modifier,
        back = FieldTopBarBack(onCancel, StartFlowTestTags.PREPARING_BACK),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(FieldSpacing.medium)) {
            CircularProgressIndicator()
            Text(step.progressText(), style = MaterialTheme.typography.bodyLarge, modifier = Modifier.testTag(StartFlowTestTags.PREPARING_STEP))
        }
        FieldButton(StartFlowCommonText.CANCEL, FieldButtonRole.SECONDARY, onCancel, Modifier.fillMaxWidth().testTag(StartFlowTestTags.PREPARING_CANCEL))
    }
}

/**
 * A failed start: the failure's own explanation (what happened, what to
 * do) and Try again (only when the request that failed is known).
 */
@Composable
fun SessionEntryFailedScreen(
    reason: SessionEntryFailure,
    onRetry: (() -> Unit)?,
    onBack: () -> Unit,
    modifier: Modifier = Modifier,
) {
    FieldScreenScaffold(
        title = SESSION_ENTRY_FAILED_TITLE,
        screenTestTag = StartFlowTestTags.FAILED_SCREEN,
        modifier = modifier,
        back = FieldTopBarBack(onBack, StartFlowTestTags.FAILED_BACK),
    ) {
        // It may hold an address, which must not be broken in two.
        FieldWholeWordText(reason.userFacingExplanation, MaterialTheme.typography.bodyLarge, textModifier = Modifier.testTag(StartFlowTestTags.FAILED_REASON))
        onRetry?.let {
            FieldButton(StartFlowCommonText.TRY_AGAIN, FieldButtonRole.MAIN, it, Modifier.fillMaxWidth().testTag(StartFlowTestTags.FAILED_RETRY))
        }
    }
}
