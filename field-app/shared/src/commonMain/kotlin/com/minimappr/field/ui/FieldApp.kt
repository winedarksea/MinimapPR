package com.minimappr.field.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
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
import androidx.compose.ui.unit.dp
import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.node.FieldCaptureServiceState
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.DiscoveredFieldHost
import com.minimappr.field.ui.live.LiveScreen

internal val SCREEN_PADDING = 16.dp
internal val ROW_SPACING = 8.dp

/** Test tags the instrumented tests look up. */
object FieldAppTestTags {
    const val SERVICE_STATE = "field-service-state"
    const val FFI_VERSION = "field-ffi-version"
    const val START_CAPTURE = "field-start-capture"
    const val STOP_CAPTURE = "field-stop-capture"
    const val DEVELOPER_TOGGLE = "field-developer-toggle"
}

/**
 * Root: Home (start a run) or Live (a SESSION / solo CAPTURE run is up),
 * with the old debug tabs (Capture, Chirp lab, Session sync panel) behind
 * the Developer overflow. A chirp-lab launch (`am start --es mode
 * chirp_lab`) opens on Developer, since that run has no live picture.
 */
@Composable
fun FieldApp(
    serviceStatus: FieldServiceStatus,
    ffiSurfaceVersion: Long,
    discoveredHosts: List<DiscoveredFieldHost>,
    readiness: FieldReadiness,
    actions: FieldAppActions,
    liveViewConfiguration: FieldLiveViewConfiguration = FieldLiveViewConfiguration(),
    /** The saved user-set phone name, edited on Home. */
    phoneName: String = "",
) {
    val chirpLabRunning = serviceStatus.mode == FieldServiceMode.CHIRP_LAB
    var showDeveloper by rememberSaveable(chirpLabRunning) { mutableStateOf(chirpLabRunning) }
    MaterialTheme {
        Surface(modifier = Modifier.fillMaxSize()) {
            Column(
                modifier = Modifier.safeDrawingPadding().padding(SCREEN_PADDING).verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(ROW_SPACING),
            ) {
                Row(modifier = Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Text("MinimapPR Field", style = MaterialTheme.typography.headlineSmall, modifier = Modifier.weight(1f))
                    TextButton(onClick = { showDeveloper = !showDeveloper }, modifier = Modifier.testTag(FieldAppTestTags.DEVELOPER_TOGGLE)) {
                        Text(if (showDeveloper) "Close developer" else "Developer ⋮")
                    }
                }
                serviceStatus.failureReason?.let { Text("Failure: $it", color = MaterialTheme.colorScheme.error) }
                when {
                    showDeveloper -> DeveloperScreen(serviceStatus, ffiSurfaceVersion, discoveredHosts, actions)
                    serviceStatus.showsLiveScreen() -> LiveScreen(serviceStatus, liveViewConfiguration, actions)
                    else -> HomeScreen(readiness, discoveredHosts, actions, phoneName)
                }
            }
        }
    }
}

private fun FieldServiceStatus.showsLiveScreen(): Boolean =
    (serviceState == FieldCaptureServiceState.STARTING || serviceState == FieldCaptureServiceState.RUNNING) &&
        (mode == FieldServiceMode.SESSION || mode == FieldServiceMode.CAPTURE)

/** The pre-skeleton debug tabs, unchanged in behaviour. */
@Composable
private fun DeveloperScreen(
    serviceStatus: FieldServiceStatus,
    ffiSurfaceVersion: Long,
    discoveredHosts: List<DiscoveredFieldHost>,
    actions: FieldAppActions,
) {
    Text("FFI surface v$ffiSurfaceVersion", modifier = Modifier.testTag(FieldAppTestTags.FFI_VERSION))
    Text(
        "Service: ${serviceStatus.serviceState}${serviceStatus.mode?.let { " (${it.wireName})" } ?: ""}",
        modifier = Modifier.testTag(FieldAppTestTags.SERVICE_STATE),
    )
    FieldScreenNavigation(initialScreen = serviceStatus.mode.toScreen()) { screen ->
        when (screen) {
            FieldScreen.CAPTURE -> CaptureScreen(serviceStatus, actions)
            FieldScreen.CHIRP_LAB -> ChirpLabScreen(serviceStatus, actions)
            FieldScreen.SESSION -> SessionScreen(serviceStatus, discoveredHosts, actions)
        }
    }
}

private fun FieldServiceMode?.toScreen(): FieldScreen = when (this) {
    FieldServiceMode.CHIRP_LAB -> FieldScreen.CHIRP_LAB
    FieldServiceMode.SESSION -> FieldScreen.SESSION
    FieldServiceMode.CAPTURE, null -> FieldScreen.CAPTURE
}

@Composable
private fun CaptureScreen(serviceStatus: FieldServiceStatus, actions: FieldAppActions) {
    val running = serviceStatus.serviceState == FieldCaptureServiceState.RUNNING
    Row(horizontalArrangement = Arrangement.spacedBy(ROW_SPACING)) {
        Button(
            onClick = actions.onStartCapture,
            enabled = !running,
            modifier = Modifier.testTag(FieldAppTestTags.START_CAPTURE),
        ) { Text("Start capture") }
        OutlinedButton(onClick = actions.onStopService, modifier = Modifier.testTag(FieldAppTestTags.STOP_CAPTURE)) { Text("Stop") }
    }
    Text("Source: ${serviceStatus.captureSourceName ?: "-"}")
    serviceStatus.session?.takeIf { serviceStatus.mode == FieldServiceMode.CAPTURE }?.let { session ->
        Text("Samples captured: ${session.capturedSampleCount}")
        Text("Capture gaps: ${session.sync?.captureGapCount ?: 0uL}")
        Text("Stage-1 triggers: ${session.stage1TriggersOpened}, onsets: ${session.stage1OnsetsDetected}")
        Text("Last notice: ${session.noticeHistory.lastOrNull() ?: "-"}")
    }
}
