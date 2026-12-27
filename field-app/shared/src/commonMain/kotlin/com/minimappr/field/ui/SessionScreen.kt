package com.minimappr.field.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import com.minimappr.field.node.FieldCaptureServiceState
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.DiscoveredFieldHost
import com.minimappr.field.ui.components.FieldButton
import com.minimappr.field.ui.components.FieldButtonRole

private const val SESSION_ID_PREVIEW_HEX_DIGITS = 8

/**
 * Stage B: host a session, join a host found by NSD, or join a typed
 * IP:port (explicit choice for networks where mDNS is filtered).
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun SessionScreen(
    serviceStatus: FieldServiceStatus,
    discoveredHosts: List<DiscoveredFieldHost>,
    actions: FieldAppActions,
) {
    val running = serviceStatus.serviceState == FieldCaptureServiceState.RUNNING
    var typedAddress by rememberSaveable { mutableStateOf("") }
    FlowRow(horizontalArrangement = Arrangement.spacedBy(ROW_SPACING), verticalArrangement = Arrangement.spacedBy(ROW_SPACING)) {
        FieldButton("Host", FieldButtonRole.MAIN, actions.onHostSession, enabled = !running)
        FieldButton("Stop", FieldButtonRole.STOP, actions.onStopService)
    }
    if (!running) {
        Text("Discovered hosts (${discoveredHosts.size}):")
        discoveredHosts.forEach { host ->
            FieldButton(
                "Join ${host.serviceName} @ ${host.hostAddress}:${host.port} sid ${host.sessionIdHex?.take(SESSION_ID_PREVIEW_HEX_DIGITS) ?: "?"}",
                FieldButtonRole.SECONDARY, onClick = { actions.onJoinDiscoveredHost(host) },
            )
        }
        OutlinedTextField(value = typedAddress, onValueChange = { typedAddress = it }, label = { Text("Host IP:port") }, singleLine = true)
        FieldButton("Join typed address", FieldButtonRole.SECONDARY, onClick = { actions.onJoinTypedAddress(typedAddress) }, enabled = typedAddress.isNotBlank())
    }
    serviceStatus.session?.takeIf { serviceStatus.mode == FieldServiceMode.SESSION }?.let { SyncStatusPanel(it) }
}
