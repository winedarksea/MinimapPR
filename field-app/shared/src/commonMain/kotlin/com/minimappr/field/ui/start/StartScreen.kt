package com.minimappr.field.ui.start

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.style.TextAlign
import com.minimappr.field.ui.components.FieldSectionHeader
import com.minimappr.field.ui.theme.FieldSpacing

/** What the Start screen can ask for. */
data class StartScreenCallbacks(
    val onOpenJoin: () -> Unit,
    val onOpenHost: () -> Unit,
    /** Solo is one tap: it starts listening straight away. */
    val onListenSolo: () -> Unit,
    val onOpenSettings: () -> Unit,
    val onBannerAction: (StartBannerAction) -> Unit,
)

/** One large Listen button, under what (if anything) keeps sounds from being named; Join and Host are smaller, below. */
@Composable
fun StartScreen(banner: StartBanner?, listenChoice: StartListenChoice, callbacks: StartScreenCallbacks, modifier: Modifier = Modifier) {
    StartFlowScaffold(
        title = StartScreenCopy.TITLE,
        screenTestTag = StartFlowTestTags.START_SCREEN,
        modifier = modifier,
        trailingAction = StartFlowTopBarAction(StartScreenCopy.SETTINGS, callbacks.onOpenSettings, StartFlowTestTags.START_SETTINGS),
    ) {
        banner?.let { StartModelBanner(it, callbacks.onBannerAction) }
        ListenButton(listenChoice, callbacks.onListenSolo)
        FieldSectionHeader(title = StartScreenCopy.TOGETHER_HEADER, supportingText = StartScreenCopy.TOGETHER_EXPLANATION)
        SessionButton(StartScreenCopy.JOIN_TITLE, callbacks.onOpenJoin, StartFlowTestTags.START_JOIN)
        SessionButton(StartScreenCopy.HOST_TITLE, callbacks.onOpenHost, StartFlowTestTags.START_HOST)
    }
}

/** Filled only when it will name sounds; without a model the download is the main thing to do. */
@Composable
private fun ListenButton(choice: StartListenChoice, onListen: () -> Unit) {
    Button(
        onClick = onListen,
        modifier = Modifier.fillMaxWidth().heightIn(min = FieldSpacing.primaryActionMinimumHeight).testTag(StartFlowTestTags.START_SOLO),
        shape = MaterialTheme.shapes.extraLarge,
        colors = if (choice.namesSounds) ButtonDefaults.buttonColors() else ButtonDefaults.filledTonalButtonColors(),
        contentPadding = PaddingValues(horizontal = FieldSpacing.extraLarge, vertical = FieldSpacing.large),
    ) {
        Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(FieldSpacing.extraSmall)) {
            Text(choice.title, style = MaterialTheme.typography.headlineSmall, textAlign = TextAlign.Center)
            Text(choice.explanation, style = MaterialTheme.typography.bodyMedium, textAlign = TextAlign.Center)
        }
    }
}

@Composable
private fun SessionButton(label: String, onClick: () -> Unit, testTag: String) {
    OutlinedButton(onClick = onClick, modifier = Modifier.fillMaxWidth().heightIn(min = FieldSpacing.minimumTouchTarget).testTag(testTag)) { Text(label) }
}
