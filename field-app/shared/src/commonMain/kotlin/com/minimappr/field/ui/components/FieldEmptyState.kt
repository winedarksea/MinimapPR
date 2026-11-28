package com.minimappr.field.ui.components

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.style.TextAlign
import com.minimappr.field.ui.theme.FieldSpacing

/** Optional button under a [FieldEmptyState] ("Enter a code", "Download"). */
data class FieldEmptyStateAction(
    val label: String,
    val onClick: () -> Unit,
    val testTag: String = FieldComponentTestTags.EMPTY_STATE_ACTION,
)

/**
 * Centered placeholder for an empty list that says what to do next
 * (Join: "No sessions on this Wi-Fi yet. Ask the host to tap Host -> Over
 * Wi-Fi."; Live species: "Listening. Birds will appear here."). [illustration]
 * is an optional slot (the shared module has no icon library dependency).
 */
@Composable
fun FieldEmptyState(
    title: String,
    message: String,
    modifier: Modifier = Modifier,
    illustration: (@Composable () -> Unit)? = null,
    action: FieldEmptyStateAction? = null,
    testTag: String = FieldComponentTestTags.EMPTY_STATE,
) {
    Column(
        modifier = modifier
            .fillMaxWidth()
            .padding(horizontal = FieldSpacing.extraLarge, vertical = FieldSpacing.extraExtraLarge)
            .testTag(testTag),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(FieldSpacing.small),
    ) {
        illustration?.invoke()
        Text(title, style = MaterialTheme.typography.titleMedium, textAlign = TextAlign.Center)
        Text(
            message,
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            textAlign = TextAlign.Center,
        )
        action?.let {
            FilledTonalButton(
                onClick = it.onClick,
                modifier = Modifier.padding(top = FieldSpacing.small).testTag(it.testTag),
            ) { Text(it.label) }
        }
    }
}
