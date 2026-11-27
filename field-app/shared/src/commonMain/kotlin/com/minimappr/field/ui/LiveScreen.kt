package com.minimappr.field.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Card
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.classify.FieldClassifierAvailability
import com.minimappr.field.classify.FieldClassifierStatus
import com.minimappr.field.classify.wireName
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.FieldSessionStatus
import kotlin.math.roundToInt

private const val BASELINE_DISPLAY_DECIMALS = 2

object LiveScreenTestTags {
    const val STATUS_STRIP = "field-live-status"
    const val SPECIES_LIST = "field-live-species"
    const val STOP = "field-live-stop"
}

/** Running session or solo listening: status strip, relative plot, species list. */
@Composable
fun LiveScreen(serviceStatus: FieldServiceStatus, configuration: FieldLiveViewConfiguration, actions: FieldAppActions) {
    val session = serviceStatus.session
    val solo = serviceStatus.mode == FieldServiceMode.CAPTURE
    Column(verticalArrangement = Arrangement.spacedBy(ROW_SPACING)) {
        Row(horizontalArrangement = Arrangement.spacedBy(ROW_SPACING)) {
            Text(
                if (solo) "Listening solo" else if (session?.isHost == true) "Hosting" else "Joined",
                style = MaterialTheme.typography.titleLarge,
            )
            OutlinedButton(onClick = actions.onStopService, modifier = Modifier.testTag(LiveScreenTestTags.STOP)) { Text("Stop") }
        }
        StatusStrip(session, serviceStatus.classifier, solo)
        RelativePlot(session?.picture, configuration)
        SpeciesList(serviceStatus, configuration)
    }
}

@Composable
private fun StatusStrip(session: FieldSessionStatus?, classifier: FieldClassifierStatus?, solo: Boolean) {
    Card(modifier = Modifier.fillMaxWidth().testTag(LiveScreenTestTags.STATUS_STRIP)) {
        Column(modifier = Modifier.padding(SCREEN_PADDING)) {
            if (!solo) {
                val partnerCount = session?.picture?.nodes?.count { !it.isSelf } ?: 0
                val connected = (session?.transport?.connectedPeerCount ?: 0) > 0
                Text("Partner: ${if (connected) "connected" else "not connected"}${if (partnerCount > 0) " ($partnerCount in session)" else ""}")
                Text("Clock: ${if (session?.sync?.sessionClockAligned == true) "aligned" else "not aligned"}")
                Text("Baseline: ${session?.baselineMeters()?.let { "${it.formatDecimals(BASELINE_DISPLAY_DECIMALS)} m" } ?: "not ranged yet"}")
            }
            Text(classifierLine(classifier))
            session?.let { Text("Stage-1 windows ${it.classification.windowsAnnounced} (on duty ${it.classification.windowsOnDuty}), detections sent ${it.classification.reportsSent}") }
            session?.failure?.let { Text("Failure: $it", color = MaterialTheme.colorScheme.error) }
        }
    }
}

/** Chirp-ranged baseline: newest couple bearing's, else the host's live peer range. */
private fun FieldSessionStatus.baselineMeters(): Double? =
    picture?.coupleBearings?.lastOrNull()?.baselineM ?: sync?.peers?.firstNotNullOfOrNull { it.rangeM }

private fun classifierLine(classifier: FieldClassifierStatus?): String {
    if (classifier == null) return "Classifier: none (model missing, Stage-1 only)"
    val state = when (val availability = classifier.availability) {
        is FieldClassifierAvailability.LoadFailed -> "load failed: ${availability.reason}"
        else -> availability.wireName.replace('_', ' ')
    }
    val busy = if (classifier.windowInFlight) "busy" else "idle"
    val latency = classifier.meanInferenceMilliseconds?.let { ", mean ${it.roundToInt()} ms" } ?: ""
    return "Classifier: $state, $busy, ${classifier.classifiedWindowCount} classified, ${classifier.droppedBusyWindowCount} dropped$latency"
}

@Composable
private fun SpeciesList(serviceStatus: FieldServiceStatus, configuration: FieldLiveViewConfiguration) {
    val rows = serviceStatus.session?.picture?.speciesRows(serviceStatus.speciesNames, configuration).orEmpty()
    Column(modifier = Modifier.testTag(LiveScreenTestTags.SPECIES_LIST), verticalArrangement = Arrangement.spacedBy(ROW_SPACING)) {
        Text("Species (${rows.size})", style = MaterialTheme.typography.titleMedium)
        if (rows.isEmpty()) Text("Nothing heard yet.")
        rows.forEach { row ->
            Column {
                val score = row.latestScore?.toDouble()?.formatDecimals(SCORE_DISPLAY_DECIMALS) ?: "-"
                val age = row.ageSeconds?.let { "${it.roundToInt()} s ago" } ?: "time unknown"
                Text("${row.commonName}  $score", style = MaterialTheme.typography.titleSmall)
                Text("Heard by ${row.heardBy.joinToString()} · $age")
                row.bearingText?.let { Text(it) }
            }
        }
    }
}
