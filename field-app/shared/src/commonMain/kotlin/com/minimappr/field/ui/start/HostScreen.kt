package com.minimappr.field.ui.start

import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import com.minimappr.field.session.entry.HostingChoice
import com.minimappr.field.ui.components.FieldButton
import com.minimappr.field.ui.components.FieldButtonRole
import com.minimappr.field.ui.components.FieldCard
import com.minimappr.field.ui.components.FieldScreenScaffold
import com.minimappr.field.ui.components.FieldStatusChip
import com.minimappr.field.ui.components.FieldTopBarBack

/** Two cards, Over Wi-Fi and Over cellular, each with its reasons, its pre-flight readiness and the button that starts it. */
@Composable
fun HostScreen(
    cards: List<HostChoiceCard>,
    onHost: (HostingChoice) -> Unit,
    onBack: () -> Unit,
    modifier: Modifier = Modifier,
    onSetUpRelay: () -> Unit = {},
) {
    FieldScreenScaffold(
        title = HOST_SCREEN_TITLE,
        screenTestTag = StartFlowTestTags.HOST_SCREEN,
        modifier = modifier,
        back = FieldTopBarBack(onBack, StartFlowTestTags.HOST_BACK),
    ) {
        // One main button at most: the first way that is ready.
        val mainChoice = cards.firstOrNull { it.canStart }?.choice
        cards.forEach { card -> HostChoice(card, isMain = card.choice == mainChoice, onHost = { onHost(card.choice) }, onSetUpRelay) }
    }
}

@Composable
private fun HostChoice(card: HostChoiceCard, isMain: Boolean, onHost: () -> Unit, onSetUpRelay: () -> Unit) {
    val (hostTag, readinessTag) = when (card.choice) {
        HostingChoice.Wifi -> StartFlowTestTags.HOST_WIFI to StartFlowTestTags.HOST_WIFI_READINESS
        HostingChoice.Cellular -> StartFlowTestTags.HOST_CELLULAR to StartFlowTestTags.HOST_CELLULAR_READINESS
    }
    FieldCard {
        Text(card.title, style = MaterialTheme.typography.titleLarge, modifier = Modifier.semantics { heading() })
        card.reasons.forEach { reason ->
            Text(reason, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        FieldStatusChip(card.readinessLabel, card.readinessTone, testTag = readinessTag)
        card.blockedExplanation?.let { why ->
            Text(why, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.testTag(StartFlowTestTags.hostBlockedExplanation(readinessTag)))
        }
        if (card.relaySetupLabel != null) {
            FieldButton(card.relaySetupLabel, FieldButtonRole.SECONDARY, onSetUpRelay, Modifier.fillMaxWidth().testTag(StartFlowTestTags.HOST_RELAY_SETUP))
        } else {
            val role = if (isMain) FieldButtonRole.MAIN else FieldButtonRole.SECONDARY
            FieldButton(card.hostLabel, role, onHost, Modifier.fillMaxWidth().testTag(hostTag), enabled = card.canStart)
        }
    }
}
