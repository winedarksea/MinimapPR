package com.minimappr.field.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextOverflow
import com.minimappr.field.ui.theme.FieldSpacing
import com.minimappr.field.ui.theme.FieldStatusTone
import com.minimappr.field.ui.theme.FieldTheme

private const val STATUS_CHIP_MAXIMUM_LINES = 2

/**
 * Compact status pill: tone-coloured fill, leading tone dot, one short label
 * ("Phone warm", "Model missing", "Synced"). Not tappable; put it inside a
 * clickable card when it needs an action. The dot carries a tone-marker test
 * tag ([FieldComponentTestTags.toneMarkerTag]).
 */
@Composable
fun FieldStatusChip(
    label: String,
    tone: FieldStatusTone,
    modifier: Modifier = Modifier,
    testTag: String = FieldComponentTestTags.STATUS_CHIP,
) {
    val toneColors = FieldTheme.statusPalette.colorsFor(tone)
    Surface(
        modifier = modifier.heightIn(min = FieldSpacing.statusChipHeight).testTag(testTag),
        shape = MaterialTheme.shapes.small,
        color = toneColors.container,
        contentColor = toneColors.content,
    ) {
        Row(
            modifier = Modifier.padding(horizontal = FieldSpacing.small, vertical = FieldSpacing.extraSmall),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(FieldSpacing.small),
        ) {
            Box(
                Modifier
                    .size(FieldSpacing.statusChipIndicatorDiameter)
                    .background(toneColors.indicator, CircleShape)
                    .testTag(FieldComponentTestTags.toneMarkerTag(testTag, tone)),
            )
            // Two lines, not one: at large font scales a one-line chip cut "model failed to load" to "model fa…".
            Text(label, style = MaterialTheme.typography.labelMedium, maxLines = STATUS_CHIP_MAXIMUM_LINES, overflow = TextOverflow.Ellipsis)
        }
    }
}

/**
 * Per-phone sync dot for the Live header. Colour alone must not carry the
 * meaning (colour-blind users, glare), so [contentDescription] is required,
 * e.g. "Pixel 7a synced"; screens usually show the phone name next to it too.
 */
@Composable
fun FieldSyncDot(
    tone: FieldStatusTone,
    contentDescription: String,
    modifier: Modifier = Modifier,
    testTag: String = FieldComponentTestTags.SYNC_DOT,
) {
    val indicator = FieldTheme.statusPalette.colorsFor(tone).indicator
    // Outer box: component tag + spoken description; inner box: the tone
    // marker tag (one node holds one test tag).
    Box(
        modifier
            .size(FieldSpacing.syncDotDiameter)
            .semantics { this.contentDescription = contentDescription }
            .testTag(testTag),
    ) {
        Box(
            Modifier
                .size(FieldSpacing.syncDotDiameter)
                .background(indicator, CircleShape)
                .border(FieldSpacing.hairlineBorder, MaterialTheme.colorScheme.surface, CircleShape)
                .testTag(FieldComponentTestTags.toneMarkerTag(testTag, tone)),
        )
    }
}
