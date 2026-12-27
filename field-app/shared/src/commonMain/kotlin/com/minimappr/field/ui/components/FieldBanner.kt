package com.minimappr.field.ui.components

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.background
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import com.minimappr.field.ui.theme.FieldSpacing
import com.minimappr.field.ui.theme.FieldStatusTone
import com.minimappr.field.ui.theme.FieldTheme

/** Optional action at the end of a [FieldBanner] ("Download", "Grant"). */
data class FieldBannerAction(
    val label: String,
    val onClick: () -> Unit,
    val testTag: String = FieldComponentTestTags.BANNER_ACTION,
)

/**
 * Full-width tone-coloured message with an optional action. The Start screen
 * shows at most one, only when something blocks use ("Bird model not
 * downloaded, 72 MB - Download").
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun FieldBanner(
    message: String,
    tone: FieldStatusTone,
    modifier: Modifier = Modifier,
    action: FieldBannerAction? = null,
    testTag: String = FieldComponentTestTags.BANNER,
) {
    val toneColors = FieldTheme.statusPalette.colorsFor(tone)
    Surface(
        modifier = modifier.fillMaxWidth().testTag(testTag),
        shape = MaterialTheme.shapes.medium,
        color = toneColors.container,
        contentColor = toneColors.content,
    ) {
        // A message too long to share its line with the action gets the full width, with the action below.
        FlowRow(
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = FieldSpacing.minimumTouchTarget)
                .padding(start = FieldSpacing.large, end = FieldSpacing.small, top = FieldSpacing.small, bottom = FieldSpacing.small),
            itemVerticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalArrangement = Arrangement.spacedBy(FieldSpacing.small),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(FieldSpacing.medium)) {
                Box(
                    Modifier
                        .size(FieldSpacing.statusChipIndicatorDiameter)
                        .background(toneColors.indicator, CircleShape)
                        .testTag(FieldComponentTestTags.toneMarkerTag(testTag, tone)),
                )
                Text(message, style = MaterialTheme.typography.bodyMedium)
            }
            action?.let {
                FieldButton(it.label, FieldButtonRole.SECONDARY, it.onClick, Modifier.testTag(it.testTag), onMessage = toneColors)
            }
        }
    }
}
