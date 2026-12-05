package com.minimappr.field.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import com.minimappr.field.ui.theme.FieldSpacing

/** How strongly a [FieldCard] stands out from its siblings. */
enum class FieldCardEmphasis {
    /** Default card on the screen background. */
    STANDARD,
    /** Selected / focused (e.g. species card highlighted in the scene): primary border, primary-container tint. */
    HIGHLIGHTED,
    /** Shown but not vouched for (e.g. a species unusual here): lowest surface, muted text. */
    MUTED,
}

/**
 * Base card: full width, padded column, flat with a hairline border (no
 * elevation shadow; shadows wash out in sunlight). Pass [onClick] to make the
 * whole card one touch target.
 */
@Composable
fun FieldCard(
    modifier: Modifier = Modifier,
    emphasis: FieldCardEmphasis = FieldCardEmphasis.STANDARD,
    onClick: (() -> Unit)? = null,
    enabled: Boolean = true,
    testTag: String = FieldComponentTestTags.CARD,
    content: @Composable ColumnScope.() -> Unit,
) {
    val colorScheme = MaterialTheme.colorScheme
    val highlighted = emphasis == FieldCardEmphasis.HIGHLIGHTED
    val colors = when (emphasis) {
        FieldCardEmphasis.HIGHLIGHTED -> CardDefaults.cardColors(containerColor = colorScheme.primaryContainer, contentColor = colorScheme.onPrimaryContainer)
        FieldCardEmphasis.MUTED -> CardDefaults.cardColors(containerColor = colorScheme.surfaceContainerLowest, contentColor = colorScheme.onSurfaceVariant)
        FieldCardEmphasis.STANDARD -> CardDefaults.cardColors(containerColor = colorScheme.surfaceContainerLow, contentColor = colorScheme.onSurface)
    }
    val border = if (highlighted) {
        BorderStroke(FieldSpacing.emphasisBorder, colorScheme.primary)
    } else {
        BorderStroke(FieldSpacing.hairlineBorder, colorScheme.outlineVariant)
    }
    val cardModifier = modifier.fillMaxWidth().testTag(testTag)
    val body: @Composable ColumnScope.() -> Unit = {
        Column(
            modifier = Modifier.padding(FieldSpacing.cardContentPadding),
            verticalArrangement = Arrangement.spacedBy(FieldSpacing.small),
            content = content,
        )
    }
    if (onClick != null) {
        Card(onClick = onClick, modifier = cardModifier, enabled = enabled, shape = MaterialTheme.shapes.large, colors = colors, border = border, content = body)
    } else {
        Card(modifier = cardModifier, shape = MaterialTheme.shapes.large, colors = colors, border = border, content = body)
    }
}
