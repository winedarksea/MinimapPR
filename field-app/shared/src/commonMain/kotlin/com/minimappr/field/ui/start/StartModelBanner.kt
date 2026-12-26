package com.minimappr.field.ui.start

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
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
            banner.technicalDetail?.let { TechnicalDetail(it) }
        }
    }
}

/** The error as the download reported it, for whoever is asked to help; closed until then. */
@Composable
private fun TechnicalDetail(detail: String) {
    var isOpen by rememberSaveable { mutableStateOf(false) }
    TextButton(
        onClick = { isOpen = !isOpen },
        modifier = Modifier.heightIn(min = FieldSpacing.minimumTouchTarget).testTag(StartFlowTestTags.START_BANNER_DETAILS_TOGGLE),
        colors = ButtonDefaults.textButtonColors(contentColor = LocalContentColor.current),
    ) { Text(if (isOpen) StartFlowCommonText.HIDE_DETAILS else StartFlowCommonText.DETAILS) }
    if (!isOpen) return
    Text(detail.wrappableAtNameParts(), style = MaterialTheme.typography.bodyMedium, modifier = Modifier.testTag(StartFlowTestTags.START_BANNER_DETAIL))
}

private const val ZERO_WIDTH_SPACE = "\u200B"

/** One failure per line, and model file names, wider than a phone, wrap after their underscores instead of inside a word. */
private fun String.wrappableAtNameParts(): String = replace("; ", "\n").replace("_", "_$ZERO_WIDTH_SPACE")
