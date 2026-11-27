package com.minimappr.field.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import com.minimappr.field.session.DiscoveredFieldHost

object HomeScreenTestTags {
    const val HOST = "field-home-host"
    const val LISTEN_SOLO = "field-home-listen-solo"
    const val JOIN_TYPED = "field-home-join-typed"
    const val READINESS = "field-home-readiness"
    const val PHONE_NAME = "field-home-phone-name"
}

/**
 * Start screen: Host, join a discovered host, join a typed IP:port (for
 * networks that filter mDNS), or Listen solo. The readiness card says what
 * is missing and which address the other phone should type.
 */
@Composable
fun HomeScreen(readiness: FieldReadiness, discoveredHosts: List<DiscoveredFieldHost>, actions: FieldAppActions, phoneName: String = "") {
    var typedAddress by rememberSaveable { mutableStateOf("") }
    Column(verticalArrangement = Arrangement.spacedBy(ROW_SPACING)) {
        ReadinessCard(readiness, actions)
        // Read when a session starts, so an edit applies to the next session.
        OutlinedTextField(
            value = phoneName,
            onValueChange = actions.onPhoneNameChanged,
            label = { Text("This phone's name") },
            supportingText = { Text("Shown on your partner's phone") },
            singleLine = true,
            modifier = Modifier.fillMaxWidth().testTag(HomeScreenTestTags.PHONE_NAME),
        )
        Button(onClick = actions.onHostSession, modifier = Modifier.fillMaxWidth().testTag(HomeScreenTestTags.HOST)) {
            Text("Host a session")
        }
        Text("Hosts on this network (${discoveredHosts.size})", style = MaterialTheme.typography.titleSmall)
        if (discoveredHosts.isEmpty()) Text("None found yet. Join by address below if discovery is blocked.")
        discoveredHosts.forEach { host ->
            OutlinedButton(onClick = { actions.onJoinDiscoveredHost(host) }, modifier = Modifier.fillMaxWidth()) {
                Text("Join ${host.serviceName} (${host.hostAddress}:${host.port})")
            }
        }
        OutlinedTextField(
            value = typedAddress,
            onValueChange = { typedAddress = it },
            label = { Text("Host IP:port") },
            singleLine = true,
            modifier = Modifier.fillMaxWidth(),
        )
        OutlinedButton(
            onClick = { actions.onJoinTypedAddress(typedAddress) },
            enabled = typedAddress.isNotBlank(),
            modifier = Modifier.fillMaxWidth().testTag(HomeScreenTestTags.JOIN_TYPED),
        ) { Text("Join by address") }
        OutlinedButton(onClick = actions.onStartCapture, modifier = Modifier.fillMaxWidth().testTag(HomeScreenTestTags.LISTEN_SOLO)) {
            Text("Listen solo")
        }
    }
}

@Composable
private fun ReadinessCard(readiness: FieldReadiness, actions: FieldAppActions) {
    Card(modifier = Modifier.fillMaxWidth().testTag(HomeScreenTestTags.READINESS)) {
        Column(modifier = Modifier.padding(SCREEN_PADDING), verticalArrangement = Arrangement.spacedBy(ROW_SPACING)) {
            Text("Readiness", style = MaterialTheme.typography.titleMedium)
            ReadinessLine("Microphone permission", readiness.recordAudioGranted)
            ReadinessLine("Notifications", readiness.notificationsGranted)
            readiness.localNetworkGranted?.let { ReadinessLine("Local network permission", it) }
            val permissionsMissing = !readiness.recordAudioGranted || !readiness.notificationsGranted || readiness.localNetworkGranted == false
            if (permissionsMissing) TextButton(onClick = actions.onRequestPermissions) { Text("Grant permissions") }
            val modelPresent = readiness.classifierModelPresent
            ReadinessLine("BirdNET model", modelPresent, if (modelPresent) null else "${readiness.classifierModelState}: Stage-1 only (run push_birdnet_model.sh)")
            ReadinessLine("Wi-Fi", readiness.wifiConnected, if (readiness.wifiConnected) null else "needed to host or join")
            Text(
                if (readiness.joinAddresses.isEmpty()) "This phone: no LAN address" else "Type on the other phone: ${readiness.joinAddresses.joinToString()}",
            )
        }
    }
}

@Composable
private fun ReadinessLine(label: String, ready: Boolean, detail: String? = null) {
    Text(
        "${if (ready) "OK" else "MISSING"}  $label${detail?.let { " ($it)" } ?: ""}",
        color = if (ready) MaterialTheme.colorScheme.onSurface else MaterialTheme.colorScheme.error,
    )
}
