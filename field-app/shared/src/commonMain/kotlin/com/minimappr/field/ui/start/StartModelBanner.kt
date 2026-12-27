package com.minimappr.field.ui.start

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import com.minimappr.field.ui.components.FieldButton
import com.minimappr.field.ui.components.FieldButtonRole
import com.minimappr.field.ui.theme.FieldSpacing
import com.minimappr.field.ui.theme.FieldStatusToneColors
import com.minimappr.field.ui.theme.FieldTheme

/** What keeps sounds from being named, how far its download is, and the one thing to do about it. */
@Composable
internal fun StartModelBanner(
    banner: StartBanner,
    /** False when listening already names some of the chosen sounds: then that is what the screen is for. */
    isWhatTheScreenIsFor: Boolean,
    onAction: (StartBannerAction) -> Unit,
) {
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
                FieldButton(
                    action.label, if (isWhatTheScreenIsFor) FieldButtonRole.MAIN else FieldButtonRole.SECONDARY,
                    onClick = { onAction(action) }, modifier = Modifier.fillMaxWidth().testTag(StartFlowTestTags.START_BANNER_ACTION), onMessage = toneColors,
                )
            }
            banner.technicalDetail?.let { TechnicalDetail(it, toneColors) }
        }
    }
}

/** The error as the download reported it, for whoever is asked to help; closed until then. */
@Composable
private fun TechnicalDetail(detail: String, bannerColors: FieldStatusToneColors) {
    var isOpen by rememberSaveable { mutableStateOf(false) }
    FieldButton(
        if (isOpen) StartFlowCommonText.HIDE_DETAILS else StartFlowCommonText.DETAILS, FieldButtonRole.MINOR,
        onClick = { isOpen = !isOpen }, modifier = Modifier.testTag(StartFlowTestTags.START_BANNER_DETAILS_TOGGLE),
        onMessage = bannerColors,
    )
    if (!isOpen) return
    Text(detail.wrappableAtNameParts(), style = MaterialTheme.typography.bodyMedium, modifier = Modifier.testTag(StartFlowTestTags.START_BANNER_DETAIL))
}

private const val ZERO_WIDTH_SPACE = "\u200B"

/** One failure per line, and model file names, wider than a phone, wrap after their underscores instead of inside a word. */
private fun String.wrappableAtNameParts(): String = replace("; ", "\n").replace("_", "_$ZERO_WIDTH_SPACE")
