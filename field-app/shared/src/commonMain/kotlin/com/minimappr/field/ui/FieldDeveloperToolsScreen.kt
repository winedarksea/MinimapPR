package com.minimappr.field.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import com.minimappr.field.node.FieldCaptureServiceState
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.DiscoveredFieldHost
import com.minimappr.field.ui.components.FieldButton
import com.minimappr.field.ui.components.FieldButtonRole

/**
 * The pre-skeleton debug tabs (Capture, Chirp lab, Session sync panel),
 * unchanged in behaviour. Reached from Settings > About > Developer tools
 * (and from the legacy Developer toggle while the shell is not wired).
 * [initialScreen] null follows the running service mode.
 */
@Composable
fun FieldDeveloperTools(
    serviceStatus: FieldServiceStatus,
    ffiSurfaceVersion: Long,
    discoveredHosts: List<DiscoveredFieldHost>,
    actions: FieldAppActions,
    initialScreen: FieldScreen? = null,
) {
    Text("FFI surface v$ffiSurfaceVersion", modifier = Modifier.testTag(FieldAppTestTags.FFI_VERSION))
    Text(
        "Service: ${serviceStatus.serviceState}${serviceStatus.mode?.let { " (${it.wireName})" } ?: ""}",
        modifier = Modifier.testTag(FieldAppTestTags.SERVICE_STATE),
    )
    FieldScreenNavigation(initialScreen = initialScreen ?: serviceStatus.mode.toScreen()) { screen ->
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

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun CaptureScreen(serviceStatus: FieldServiceStatus, actions: FieldAppActions) {
    val running = serviceStatus.serviceState == FieldCaptureServiceState.RUNNING
    FlowRow(horizontalArrangement = Arrangement.spacedBy(ROW_SPACING), verticalArrangement = Arrangement.spacedBy(ROW_SPACING)) {
        FieldButton("Start capture", FieldButtonRole.MAIN, actions.onStartCapture, Modifier.testTag(FieldAppTestTags.START_CAPTURE), enabled = !running)
        FieldButton("Stop", FieldButtonRole.STOP, actions.onStopService, Modifier.testTag(FieldAppTestTags.STOP_CAPTURE))
    }
    Text("Source: ${serviceStatus.captureSourceName ?: "-"}")
    serviceStatus.session?.takeIf { serviceStatus.mode == FieldServiceMode.CAPTURE }?.let { session ->
        Text("Samples captured: ${session.capturedSampleCount}")
        Text("Capture gaps: ${session.sync?.captureGapCount ?: 0uL}")
        Text("Stage-1 triggers: ${session.stage1TriggersOpened}, onsets: ${session.stage1OnsetsDetected}")
        Text("Last notice: ${session.noticeHistory.lastOrNull() ?: "-"}")
    }
}
