package com.minimappr.field.ui.components

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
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
import androidx.compose.material3.TextButton
import androidx.compose.material3.ButtonDefaults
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
        Row(
            modifier = Modifier
                .heightIn(min = FieldSpacing.minimumTouchTarget)
                .padding(start = FieldSpacing.large, end = FieldSpacing.small, top = FieldSpacing.small, bottom = FieldSpacing.small),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(FieldSpacing.medium),
        ) {
            Box(
                Modifier
                    .size(FieldSpacing.statusChipIndicatorDiameter)
                    .background(toneColors.indicator, CircleShape)
                    .testTag(FieldComponentTestTags.toneMarkerTag(testTag, tone)),
            )
            Text(message, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.weight(1f))
            action?.let {
                TextButton(
                    onClick = it.onClick,
                    colors = ButtonDefaults.textButtonColors(contentColor = toneColors.content),
                    modifier = Modifier.testTag(it.testTag),
                ) { Text(it.label, style = MaterialTheme.typography.labelLarge) }
            }
        }
    }
}
