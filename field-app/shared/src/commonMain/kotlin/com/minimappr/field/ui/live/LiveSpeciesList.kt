package com.minimappr.field.ui.live

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.classify.FieldRegionalMark
import com.minimappr.field.ui.components.FieldButton
import com.minimappr.field.ui.components.FieldButtonRole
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
        LiveSpeciesCardView(card, selected = card.soundKey == rows.highlightedSoundKey, onClick = { rows.onToggleHighlight(card.soundKey) })
    }
    if (!cards.isCutAt(rows.maximumRowCount)) return
    FieldButton(
        if (showAll) LiveUserFacingText.SHOW_FEWER else LiveUserFacingText.showAllRecent(cards.size),
        FieldButtonRole.MINOR, onClick = { showAll = !showAll }, modifier = Modifier.testTag(rows.showAllTestTag),
    )
}

@Composable
internal fun LiveSpeciesList(
    cards: LiveSpeciesListCards,
    configuration: FieldLiveViewConfiguration,
    highlightedSoundKey: LiveSoundKey?,
    onToggleHighlight: (LiveSoundKey) -> Unit,
) {
    fun rows(maximumRowCount: Int, showAllTestTag: String) = LiveCappedRows(maximumRowCount, showAllTestTag, highlightedSoundKey, onToggleHighlight)
    fun chosenSoundRows(showAllTestTag: String) = rows(configuration.speciesListMaximumRowCount, showAllTestTag)
    val (droneCards, gunshotExplosionCards, birdCards, otherSoundCards) = cards
    AlertingCategoryList(droneCards, LiveUserFacingText.DRONES_HEADER, LiveScreenTestTags.DRONE_LIST, chosenSoundRows(LiveScreenTestTags.SHOW_ALL_DRONES))
    AlertingCategoryList(
        gunshotExplosionCards, LiveUserFacingText.GUNSHOTS_EXPLOSIONS_HEADER, LiveScreenTestTags.GUNSHOT_EXPLOSION_LIST,
        chosenSoundRows(LiveScreenTestTags.SHOW_ALL_GUNSHOTS_EXPLOSIONS),
    )
    // Without any, the empty headline above already says so.
    if (birdCards.isNotEmpty()) {
        Column(modifier = Modifier.testTag(LiveScreenTestTags.SPECIES_LIST), verticalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
            FieldSectionHeader(title = LiveUserFacingText.RECENT_CALLS_HEADER, supportingText = LiveUserFacingText.RECENT_CALLS_SUPPORTING)
            CappedCardRows(birdCards, chosenSoundRows(LiveScreenTestTags.SHOW_ALL_BIRDS))
        }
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
            CappedCardRows(otherSoundCards, rows(configuration.otherSoundsMaximumRowCount, LiveScreenTestTags.SHOW_ALL_OTHER_SOUNDS))
        }
    }
}

/** Name, age and newest place; tapped, also the scores and every place, while the scene highlights them. */
@Composable
private fun LiveSpeciesCardView(card: LiveSpeciesCard, selected: Boolean, onClick: () -> Unit) {
    val spoken = card.spokenText(selected)
    FieldCard(
        modifier = Modifier.semantics {
            contentDescription = spoken
            stateDescription = if (selected) LiveUserFacingText.DETAIL_SHOWN else LiveUserFacingText.DETAIL_HIDDEN
        },
        emphasis = when {
            selected -> FieldCardEmphasis.HIGHLIGHTED
            card.regionalMark != FieldRegionalMark.NONE -> FieldCardEmphasis.MUTED
            else -> FieldCardEmphasis.STANDARD
        },
        onClick = onClick,
        testTag = LiveScreenTestTags.speciesCard(card.soundKey),
    ) {
        Text(card.commonName, style = MaterialTheme.typography.titleMedium)
        Text(card.lastHeardText(), style = MaterialTheme.typography.bodyMedium)
        if (selected) {
            card.detailLines().forEach { Text(it, style = MaterialTheme.typography.bodyMedium) }
        } else {
            Text(card.newestPlaceText(), style = MaterialTheme.typography.bodyMedium)
        }
        card.regionalMark.text()?.let {
            Text(it, style = MaterialTheme.typography.bodySmall, modifier = Modifier.testTag(LiveScreenTestTags.regionalMark(card.soundKey)))
        }
    }
}

internal fun LiveSpeciesCard.newestPlaceText(): String {
    val newest = locations.first().where.text()
    // Where a bird was before it was heard again is not another place it is at; the detail tells it.
    // Nor is a call that phones heard without telling where from.
    val others = locations.drop(1).count { !it.isLastPlaced && it.where !is LiveSoundWhere.HeardNearby }
    return if (others == 0) newest else "$newest, ${LiveUserFacingText.morePlaces(others)}"
}

/** One line per drawn bird or call: two robins are two lines, each with its own time. */
private fun LiveSpeciesCard.detailLines(): List<String> = locations.map { it.detailText() } + callCountText() + LiveUserFacingText.score(confidenceText())

private fun LiveSpeciesCard.spokenText(withDetail: Boolean): String =
    spokenCall(commonName, lastHeardText(), if (withDetail) detailLines().joinToString() else newestPlaceText(), regionalMark)
