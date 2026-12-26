package com.minimappr.field.ui.start

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import com.minimappr.field.session.entry.HostingChoice
import com.minimappr.field.ui.components.FieldChoiceCard
import com.minimappr.field.ui.components.FieldStatusChip
import com.minimappr.field.ui.theme.FieldSpacing

/** Two cards, Over Wi-Fi and Over cellular, each with its reasons and its pre-flight readiness. */
@Composable
fun HostScreen(
    cards: List<HostChoiceCard>,
    onHost: (HostingChoice) -> Unit,
    onBack: () -> Unit,
    modifier: Modifier = Modifier,
    onSetUpRelay: () -> Unit = {},
) {
    StartFlowScaffold(
        title = HOST_SCREEN_TITLE,
        screenTestTag = StartFlowTestTags.HOST_SCREEN,
        modifier = modifier,
        backButton = StartFlowBackButton(onBack, StartFlowTestTags.HOST_BACK),
    ) {
        cards.forEach { card ->
            val (cardTag, readinessTag) = when (card.choice) {
                HostingChoice.Wifi -> StartFlowTestTags.HOST_WIFI to StartFlowTestTags.HOST_WIFI_READINESS
                HostingChoice.Cellular -> StartFlowTestTags.HOST_CELLULAR to StartFlowTestTags.HOST_CELLULAR_READINESS
            }
            FieldChoiceCard(
                title = card.title,
                explanation = card.reasons.first(),
                onClick = { onHost(card.choice) },
                enabled = card.canStart,
                testTag = cardTag,
                supportingContent = { HostCardDetails(card, readinessTag) },
            )
            // Beside the card, not in it: the card itself is one disabled touch target.
            if (card.offersRelaySetup) {
                FilledTonalButton(
                    onClick = onSetUpRelay,
                    modifier = Modifier.fillMaxWidth().heightIn(min = FieldSpacing.minimumTouchTarget).testTag(StartFlowTestTags.HOST_RELAY_SETUP),
                ) { Text(RelaySetupCopy.TITLE) }
            }
        }
    }
}

@Composable
private fun HostCardDetails(card: HostChoiceCard, readinessTag: String) {
    Column(verticalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
        card.reasons.drop(1).forEach { reason ->
            Text(reason, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        FieldStatusChip(card.readinessLabel, card.readinessTone, testTag = readinessTag)
        card.blockedExplanation?.let { why ->
            Text(why, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.testTag(StartFlowTestTags.hostBlockedExplanation(readinessTag)))
        }
    }
}
