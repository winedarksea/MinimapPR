package com.minimappr.field.ui.components

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import com.minimappr.field.ui.theme.FieldSpacing

/**
 * Large one-tap choice: title + one explanation line, the whole card is the
 * touch target. Used by Start (Join / Host / Solo) and Host (Over Wi-Fi /
 * Over cellular).
 *
 * - [leading]: optional glyph slot, drawn in the primary colour.
 * - [supportingContent]: optional extra rows under the explanation, e.g. the
 *   Host cards' readiness chip and "why not" text.
 * - [enabled] = false greys the card and ignores taps; say why in
 *   [supportingContent] (a disabled card with no reason is a dead end).
 */
@Composable
fun FieldChoiceCard(
    title: String,
    explanation: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    leading: (@Composable () -> Unit)? = null,
    supportingContent: (@Composable () -> Unit)? = null,
    testTag: String = FieldComponentTestTags.CHOICE_CARD,
) {
    val colorScheme = MaterialTheme.colorScheme
    Card(
        onClick = onClick,
        enabled = enabled,
        modifier = modifier
            .fillMaxWidth()
            .heightIn(min = FieldSpacing.choiceCardMinimumHeight)
            .testTag(testTag),
        shape = MaterialTheme.shapes.extraLarge,
        colors = CardDefaults.cardColors(
            containerColor = colorScheme.surfaceContainerHigh,
            contentColor = colorScheme.onSurface,
            disabledContainerColor = colorScheme.surfaceContainerLow,
            disabledContentColor = colorScheme.onSurfaceVariant,
        ),
    ) {
        Row(
            modifier = Modifier.padding(horizontal = FieldSpacing.extraLarge, vertical = FieldSpacing.large),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(FieldSpacing.large),
        ) {
            leading?.let { glyph ->
                Box(contentAlignment = Alignment.Center) { glyph() }
            }
            Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(FieldSpacing.extraSmall)) {
                Text(
                    title,
                    style = MaterialTheme.typography.titleLarge,
                    color = if (enabled) colorScheme.primary else colorScheme.onSurfaceVariant,
                )
                Text(explanation, style = MaterialTheme.typography.bodyMedium, color = colorScheme.onSurfaceVariant)
                supportingContent?.let {
                    Box(modifier = Modifier.padding(top = FieldSpacing.extraSmall)) { it() }
                }
            }
        }
    }
}
