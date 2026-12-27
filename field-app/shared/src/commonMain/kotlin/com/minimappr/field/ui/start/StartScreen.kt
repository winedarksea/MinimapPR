package com.minimappr.field.ui.start

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.onClick
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextAlign
import com.minimappr.field.ui.components.FieldButton
import com.minimappr.field.ui.components.FieldButtonRole
import com.minimappr.field.ui.components.FieldCard
import com.minimappr.field.ui.components.FieldIcons
import com.minimappr.field.ui.components.FieldScreenScaffold
import com.minimappr.field.ui.components.FieldSectionHeader
import com.minimappr.field.ui.components.FieldTopBarAction
import com.minimappr.field.ui.theme.FieldSpacing

/** What the Start screen can ask for. */
data class StartScreenCallbacks(
    val onOpenJoin: () -> Unit,
    val onOpenHost: () -> Unit,
    val onChooseSounds: () -> Unit,
    /** Solo is one tap: it starts listening straight away. */
    val onListenSolo: () -> Unit,
    val onOpenSettings: () -> Unit,
    val onBannerAction: (StartBannerAction) -> Unit,
)

/** One large Listen button with the sounds it names, under what (if anything) keeps them from being named; Join and Host are smaller, below. */
@Composable
fun StartScreen(banner: StartBanner?, listenChoice: StartListenChoice, callbacks: StartScreenCallbacks, modifier: Modifier = Modifier) {
    FieldScreenScaffold(
        title = StartScreenCopy.TITLE,
        screenTestTag = StartFlowTestTags.START_SCREEN,
        modifier = modifier,
        trailingAction = FieldTopBarAction(FieldIcons.SettingsGear, StartScreenCopy.SETTINGS, callbacks.onOpenSettings, StartFlowTestTags.START_SETTINGS),
    ) {
        banner?.let { StartModelBanner(it, isWhatTheScreenIsFor = !listenChoice.namesSounds, callbacks.onBannerAction) }
        ListenButton(listenChoice, callbacks.onListenSolo)
        ChosenSounds(listenChoice.soundsText, callbacks.onChooseSounds)
        FieldSectionHeader(title = StartScreenCopy.TOGETHER_HEADER, supportingText = StartScreenCopy.TOGETHER_EXPLANATION)
        FieldButton(StartScreenCopy.JOIN_TITLE, FieldButtonRole.SECONDARY, callbacks.onOpenJoin, Modifier.fillMaxWidth().testTag(StartFlowTestTags.START_JOIN))
        FieldButton(StartScreenCopy.HOST_TITLE, FieldButtonRole.SECONDARY, callbacks.onOpenHost, Modifier.fillMaxWidth().testTag(StartFlowTestTags.START_HOST))
    }
}

/** The main action only when it will name sounds; without a model the download is. */
@Composable
private fun ListenButton(choice: StartListenChoice, onListen: () -> Unit) {
    FieldButton(
        if (choice.namesSounds) FieldButtonRole.MAIN else FieldButtonRole.SECONDARY,
        onListen,
        Modifier.fillMaxWidth().heightIn(min = FieldSpacing.primaryActionMinimumHeight).testTag(StartFlowTestTags.START_SOLO),
    ) {
        Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(FieldSpacing.extraSmall)) {
            Text(choice.title, style = MaterialTheme.typography.headlineSmall, textAlign = TextAlign.Center)
            Text(choice.explanation, style = MaterialTheme.typography.bodyMedium, textAlign = TextAlign.Center)
        }
    }
}

/** The whole line is the button, so it is easy to hit; TalkBack reads it with what a tap does. */
@Composable
private fun ChosenSounds(soundsText: String, onChange: () -> Unit) {
    FieldCard(
        modifier = Modifier.semantics {
            role = Role.Button
            onClick(label = StartScreenCopy.CHANGE_SOUNDS_SPOKEN, action = null)
        },
        onClick = onChange,
        testTag = StartFlowTestTags.START_SOUNDS,
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(FieldSpacing.medium)) {
            Text(soundsText, style = MaterialTheme.typography.bodyLarge, modifier = Modifier.weight(1f))
            Text(StartScreenCopy.CHANGE_SOUNDS, style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.primary)
        }
    }
}
