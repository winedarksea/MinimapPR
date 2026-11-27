package com.minimappr.field.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Card
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import kotlin.math.roundToInt

private val STATUS_CARD_PADDING = 12.dp
private val SPECIES_ROW_SPACING = 6.dp
private const val STATUS_SEGMENT_SEPARATOR = " · "

object LiveScreenTestTags {
    const val STATUS_STRIP = "field-live-status"
    const val SPECIES_LIST = "field-live-species"
    const val OTHER_SOUNDS_LIST = "field-live-other-sounds"
    const val STOP = "field-live-stop"
}

/**
 * Running session or solo listening: compact status strip, relative plot
 * (height-capped), birds, then a muted "Other sounds" group. The whole
 * screen scrolls inside [FieldApp]'s scrolling column.
 */
@Composable
fun LiveScreen(serviceStatus: FieldServiceStatus, configuration: FieldLiveViewConfiguration, actions: FieldAppActions) {
    val session = serviceStatus.session
    val solo = serviceStatus.mode == FieldServiceMode.CAPTURE
    Column(verticalArrangement = Arrangement.spacedBy(ROW_SPACING)) {
        Row(modifier = Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text(
                when {
                    solo -> "Listening solo"
                    session == null -> "Starting…"
                    session.isHost -> "Hosting"
                    else -> "Joined"
                },
                style = MaterialTheme.typography.titleMedium,
            )
            Spacer(Modifier.weight(1f))
            OutlinedButton(onClick = actions.onStopService, modifier = Modifier.testTag(LiveScreenTestTags.STOP)) { Text("Stop") }
        }
        StatusStrip(liveStatusLines(session, serviceStatus.classifier, solo))
        RelativePlot(session?.picture, serviceStatus.speciesNames, configuration)
        if (session?.picture?.coupleBearings?.isNotEmpty() == true) {
            Text(
                "Each bearing is drawn twice: two phones can't tell which side of their line a bird is on.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        SpeciesLists(serviceStatus, configuration)
    }
}

@Composable
private fun StatusStrip(lines: List<List<StatusSegment>>) {
    val problemColor = MaterialTheme.colorScheme.error
    Card(modifier = Modifier.fillMaxWidth().testTag(LiveScreenTestTags.STATUS_STRIP)) {
        Column(modifier = Modifier.padding(STATUS_CARD_PADDING)) {
            lines.forEach { segments ->
                Text(
                    buildAnnotatedString {
                        segments.forEachIndexed { index, segment ->
                            if (index > 0) append(STATUS_SEGMENT_SEPARATOR)
                            withStyle(SpanStyle(color = if (segment.isProblem) problemColor else Color.Unspecified)) { append(segment.text) }
                        }
                    },
                    style = MaterialTheme.typography.bodyMedium,
                )
            }
        }
    }
}

@Composable
private fun SpeciesLists(serviceStatus: FieldServiceStatus, configuration: FieldLiveViewConfiguration) {
    val rows = serviceStatus.session?.picture?.speciesRows(serviceStatus.speciesNames, configuration).orEmpty()
    val (otherSoundRows, birdRows) = rows.partition { it.category == FieldSoundCategory.OTHER_SOUND }
    Column(modifier = Modifier.testTag(LiveScreenTestTags.SPECIES_LIST), verticalArrangement = Arrangement.spacedBy(SPECIES_ROW_SPACING)) {
        Text("Birds (${birdRows.size})", style = MaterialTheme.typography.titleMedium)
        if (birdRows.isEmpty()) Text("Nothing heard yet.", color = MaterialTheme.colorScheme.onSurfaceVariant)
        birdRows.take(configuration.speciesListMaximumRowCount).forEach { row -> BirdRow(row) }
    }
    if (otherSoundRows.isNotEmpty()) {
        val muted = MaterialTheme.colorScheme.onSurfaceVariant
        Column(modifier = Modifier.testTag(LiveScreenTestTags.OTHER_SOUNDS_LIST)) {
            Text("Other sounds", style = MaterialTheme.typography.titleSmall, color = muted)
            otherSoundRows.take(configuration.otherSoundsMaximumRowCount).forEach { row ->
                Text("${row.commonName} ${row.scoreText()} · ${row.callCountText()} · ${row.heardBy.joinToString()} · ${row.ageText()}", style = MaterialTheme.typography.bodySmall, color = muted)
            }
        }
    }
}

@Composable
private fun BirdRow(row: SpeciesRow) {
    Column {
        Text("${row.commonName}  ${row.scoreText()}", style = MaterialTheme.typography.titleSmall, maxLines = 1, overflow = TextOverflow.Ellipsis)
        Text("${row.callCountText()} · ${row.heardBy.joinToString()} · ${row.ageText()}", style = MaterialTheme.typography.bodyMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
        row.bearingText?.let {
            Text(it, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
    }
}

private fun SpeciesRow.scoreText(): String = latestScore?.toDouble()?.formatDecimals(SCORE_DISPLAY_DECIMALS) ?: "-"

private fun SpeciesRow.ageText(): String = ageSeconds?.let { "${it.roundToInt()} s ago" } ?: "time unknown"
