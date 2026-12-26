package com.minimappr.field.ui.start

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import com.minimappr.field.ui.theme.FieldSpacing
import com.minimappr.field.ui.theme.FieldTheme

/** What keeps sounds from being named, how far its download is, and the one thing to do about it. */
@Composable
internal fun StartModelBanner(banner: StartBanner, onAction: (StartBannerAction) -> Unit) {
    val toneColors = FieldTheme.statusPalette.colorsFor(banner.tone)
    Surface(
        modifier = Modifier.fillMaxWidth().testTag(StartFlowTestTags.START_BANNER),
        shape = MaterialTheme.shapes.large,
        color = toneColors.container,
        contentColor = toneColors.content,
    ) {
        Column(modifier = Modifier.padding(FieldSpacing.cardContentPadding), verticalArrangement = Arrangement.spacedBy(FieldSpacing.medium)) {
            Text(banner.message, style = MaterialTheme.typography.bodyLarge)
            banner.downloadedFraction?.let { fraction ->
                LinearProgressIndicator(progress = { fraction }, modifier = Modifier.fillMaxWidth().testTag(StartFlowTestTags.START_BANNER_PROGRESS))
            }
            banner.action?.let { action ->
                Button(
                    onClick = { onAction(action) },
                    modifier = Modifier.fillMaxWidth().heightIn(min = FieldSpacing.minimumTouchTarget).testTag(StartFlowTestTags.START_BANNER_ACTION),
                ) { Text(action.label) }
            }
        }
    }
}
