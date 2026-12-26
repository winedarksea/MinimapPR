package com.minimappr.field.ui.live

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.style.TextOverflow
import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.ui.components.FieldCard
import com.minimappr.field.ui.components.FieldCardEmphasis
import com.minimappr.field.ui.components.FieldSectionHeader
import com.minimappr.field.ui.components.FieldSectionHeaderAction
import com.minimappr.field.ui.theme.FieldSpacing

/** The species list's groups by sound category, each newest first. */
internal data class LiveSpeciesListCards(
    val droneCards: List<LiveSpeciesCard>,
    val gunshotExplosionCards: List<LiveSpeciesCard>,
    val birdCards: List<LiveSpeciesCard>,
    val otherSoundCards: List<LiveSpeciesCard>,
)

/**
 * Drone cards and gunshot / explosion cards (each only when any), bird cards (tap to highlight in the scene,
 * tap again to clear), then "Other sounds" collapsed behind Show / Hide.
 */
@Composable
private fun AlertingCategoryList(
    cards: List<LiveSpeciesCard>,
    title: String,
    testTag: String,
    rows: LiveCappedRows,
) {
    if (cards.isEmpty()) return
    Column(modifier = Modifier.testTag(testTag), verticalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
        FieldSectionHeader(title = title)
        CappedCardRows(cards, rows)
    }
}

/** How one list cuts its rows and highlights a tapped one. */
private data class LiveCappedRows(
    val maximumRowCount: Int,
    val showAllTestTag: String,
    val highlightedSoundKey: LiveSoundKey?,
    val onToggleHighlight: (LiveSoundKey) -> Unit,
)

internal fun <Row> List<Row>.isCutAt(maximumRowCount: Int): Boolean = size > maximumRowCount

internal fun <Row> List<Row>.shownRows(maximumRowCount: Int, showAll: Boolean): List<Row> = if (showAll) this else take(maximumRowCount)

/** The newest rows up to the cap, then "Show all recent (n)" whenever the cap hides any. */
@Composable
private fun CappedCardRows(cards: List<LiveSpeciesCard>, rows: LiveCappedRows) {
    var showAll by rememberSaveable(rows.showAllTestTag) { mutableStateOf(false) }
    cards.shownRows(rows.maximumRowCount, showAll).forEach { card ->
        LiveSpeciesCardView(card, highlighted = card.soundKey == rows.highlightedSoundKey, onClick = { rows.onToggleHighlight(card.soundKey) })
    }
    if (!cards.isCutAt(rows.maximumRowCount)) return
    TextButton(onClick = { showAll = !showAll }, modifier = Modifier.testTag(rows.showAllTestTag)) {
        Text(if (showAll) LiveUserFacingText.SHOW_FEWER else LiveUserFacingText.showAllRecent(cards.size))
    }
}

@Composable
internal fun LiveSpeciesList(
    cards: LiveSpeciesListCards,
    configuration: FieldLiveViewConfiguration,
    highlightedSoundKey: LiveSoundKey?,
    onToggleHighlight: (LiveSoundKey) -> Unit,
) {
    fun alertingOrOtherRows(showAllTestTag: String) =
        LiveCappedRows(configuration.otherSoundsMaximumRowCount, showAllTestTag, highlightedSoundKey, onToggleHighlight)
    val (droneCards, gunshotExplosionCards, birdCards, otherSoundCards) = cards
    AlertingCategoryList(droneCards, LiveUserFacingText.DRONES_HEADER, LiveScreenTestTags.DRONE_LIST, alertingOrOtherRows(LiveScreenTestTags.SHOW_ALL_DRONES))
    AlertingCategoryList(
        gunshotExplosionCards, LiveUserFacingText.GUNSHOTS_EXPLOSIONS_HEADER, LiveScreenTestTags.GUNSHOT_EXPLOSION_LIST,
        alertingOrOtherRows(LiveScreenTestTags.SHOW_ALL_GUNSHOTS_EXPLOSIONS),
    )
    Column(modifier = Modifier.testTag(LiveScreenTestTags.SPECIES_LIST), verticalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
        FieldSectionHeader(title = LiveUserFacingText.BIRDS_HEADER, supportingText = if (birdCards.isEmpty()) null else LiveUserFacingText.BIRDS_SUPPORTING)
        if (birdCards.isEmpty()) {
            Text(LiveUserFacingText.NOTHING_HEARD_YET, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.testTag(LiveScreenTestTags.SPECIES_EMPTY))
        }
        CappedCardRows(birdCards, LiveCappedRows(configuration.speciesListMaximumRowCount, LiveScreenTestTags.SHOW_ALL_BIRDS, highlightedSoundKey, onToggleHighlight))
    }
    if (otherSoundCards.isEmpty()) return
    var otherSoundsExpanded by rememberSaveable { mutableStateOf(false) }
    FieldSectionHeader(
        title = LiveUserFacingText.otherSoundsHeader(otherSoundCards.size),
        action = FieldSectionHeaderAction(
            label = if (otherSoundsExpanded) LiveUserFacingText.HIDE else LiveUserFacingText.SHOW,
            onClick = { otherSoundsExpanded = !otherSoundsExpanded },
            testTag = LiveScreenTestTags.OTHER_SOUNDS_TOGGLE,
        ),
        testTag = LiveScreenTestTags.OTHER_SOUNDS_HEADER,
    )
    if (otherSoundsExpanded) {
        Column(modifier = Modifier.testTag(LiveScreenTestTags.OTHER_SOUNDS_LIST), verticalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
            CappedCardRows(otherSoundCards, alertingOrOtherRows(LiveScreenTestTags.SHOW_ALL_OTHER_SOUNDS))
        }
    }
}

@Composable
private fun LiveSpeciesCardView(card: LiveSpeciesCard, highlighted: Boolean, onClick: () -> Unit) {
    FieldCard(
        emphasis = when {
            highlighted -> FieldCardEmphasis.HIGHLIGHTED
            card.unlikelyHere -> FieldCardEmphasis.MUTED
            else -> FieldCardEmphasis.STANDARD
        },
        onClick = onClick,
        testTag = LiveScreenTestTags.speciesCard(card.soundKey),
    ) {
        Row(modifier = Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text(card.commonName, style = MaterialTheme.typography.titleMedium, maxLines = 2, overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f))
            Text(card.confidenceText(), style = MaterialTheme.typography.labelLarge)
        }
        Text("${card.callCountText()} · ${card.lastHeardText()}", style = MaterialTheme.typography.bodyMedium)
        // One line per drawn bird or call: two robins are two lines, each with its own time.
        card.locations.forEach { location ->
            Text(location.text(), style = MaterialTheme.typography.bodyMedium, maxLines = 2, overflow = TextOverflow.Ellipsis)
        }
        if (card.unlikelyHere) {
            Text(LiveUserFacingText.UNUSUAL_HERE, style = MaterialTheme.typography.bodySmall, modifier = Modifier.testTag(LiveScreenTestTags.unusualHere(card.soundKey)))
        }
    }
}
