package com.minimappr.field.ui.live

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.style.TextOverflow
import com.minimappr.field.ui.components.FieldCard
import com.minimappr.field.ui.components.FieldCardEmphasis
import com.minimappr.field.ui.components.FieldSectionHeader
import com.minimappr.field.ui.components.FieldSectionHeaderAction
import com.minimappr.field.ui.theme.FieldSpacing

/**
 * Bird cards (tap to highlight in the scene, tap again to clear), then
 * "Other sounds" collapsed behind a Show / Hide action.
 */
@Composable
internal fun LiveSpeciesList(
    birdCards: List<LiveSpeciesCard>,
    otherSoundCards: List<LiveSpeciesCard>,
    highlightedSoundKey: LiveSoundKey?,
    onToggleHighlight: (LiveSoundKey) -> Unit,
) {
    Column(modifier = Modifier.testTag(LiveScreenTestTags.SPECIES_LIST), verticalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
        FieldSectionHeader(title = "Birds", supportingText = if (birdCards.isEmpty()) null else "Tap one to find it above")
        if (birdCards.isEmpty()) {
            Text("Nothing heard yet.", color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.testTag(LiveScreenTestTags.SPECIES_EMPTY))
        }
        birdCards.forEach { card -> LiveSpeciesCardView(card, highlighted = card.soundKey == highlightedSoundKey, onClick = { onToggleHighlight(card.soundKey) }) }
    }
    if (otherSoundCards.isEmpty()) return
    var otherSoundsExpanded by rememberSaveable { mutableStateOf(false) }
    FieldSectionHeader(
        title = "Other sounds (${otherSoundCards.size})",
        action = FieldSectionHeaderAction(
            label = if (otherSoundsExpanded) "Hide" else "Show",
            onClick = { otherSoundsExpanded = !otherSoundsExpanded },
            testTag = LiveScreenTestTags.OTHER_SOUNDS_TOGGLE,
        ),
        testTag = LiveScreenTestTags.OTHER_SOUNDS_HEADER,
    )
    if (otherSoundsExpanded) {
        Column(modifier = Modifier.testTag(LiveScreenTestTags.OTHER_SOUNDS_LIST), verticalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
            otherSoundCards.forEach { card -> LiveSpeciesCardView(card, highlighted = card.soundKey == highlightedSoundKey, onClick = { onToggleHighlight(card.soundKey) }) }
        }
    }
}

@Composable
private fun LiveSpeciesCardView(card: LiveSpeciesCard, highlighted: Boolean, onClick: () -> Unit) {
    FieldCard(
        emphasis = if (highlighted) FieldCardEmphasis.HIGHLIGHTED else FieldCardEmphasis.STANDARD,
        onClick = onClick,
        testTag = LiveScreenTestTags.speciesCard(card.soundKey),
    ) {
        Row(modifier = Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text(card.commonName, style = MaterialTheme.typography.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f))
            Text(card.confidenceText(), style = MaterialTheme.typography.labelLarge)
        }
        Text("${card.callCountText()} · ${card.lastHeardText()}", style = MaterialTheme.typography.bodyMedium)
        Text(card.where.text(), style = MaterialTheme.typography.bodyMedium, maxLines = 2, overflow = TextOverflow.Ellipsis)
    }
}
