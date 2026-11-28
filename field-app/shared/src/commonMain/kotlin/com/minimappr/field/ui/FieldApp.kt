package com.minimappr.field.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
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
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.DiscoveredFieldHost
import com.minimappr.field.ui.live.LiveScreen
import com.minimappr.field.ui.start.FieldServicesApp
import com.minimappr.field.ui.start.FieldServicesAppInputs
import com.minimappr.field.ui.start.runShowsLiveScreen
import com.minimappr.field.ui.theme.FieldTheme
import com.minimappr.field.ui.theme.fieldScreenInsetsPadding

internal val SCREEN_PADDING = 16.dp
internal val ROW_SPACING = 8.dp

/** Test tags the instrumented tests look up. */
object FieldAppTestTags {
    const val SERVICE_STATE = "field-service-state"
    const val FFI_VERSION = "field-ffi-version"
    const val START_CAPTURE = "field-start-capture"
    const val STOP_CAPTURE = "field-stop-capture"

    /** Legacy home flow only (services == null); the services flow reaches developer tools through Settings. */
    const val DEVELOPER_TOGGLE = "field-developer-toggle"
}

/**
 * Installs a system-back handler while `enabled`. Compose Multiplatform 1.9's
 * common BackHandler lives in an artifact `shared` does not depend on, so
 * the Android shell passes `{ enabled, onBack -> BackHandler(enabled, onBack) }`
 * (androidx.activity.compose). The default does nothing: back falls through
 * to the platform, and every screen also has an on-screen Back.
 */
typealias FieldPlatformBackHandler = @Composable (enabled: Boolean, onBack: () -> Unit) -> Unit

private val NoPlatformBackHandler: FieldPlatformBackHandler = { _, _ -> }

/**
 * Root. With [services] (the shell's session-entry coordinator, stores and
 * chain editor) it runs the Start flow: Start / Join / Host / Solo,
 * Settings with developer tools under About, Preparing / Failed, and Live
 * with the Invite card. Without services it renders the legacy home flow
 * (Home or Live, developer tabs behind a toggle) so a shell that has not
 * wired services yet keeps working; that path is slated for deletion.
 */
@Composable
fun FieldApp(
    serviceStatus: FieldServiceStatus,
    ffiSurfaceVersion: Long,
    discoveredHosts: List<DiscoveredFieldHost>,
    readiness: FieldReadiness,
    actions: FieldAppActions,
    liveViewConfiguration: FieldLiveViewConfiguration = FieldLiveViewConfiguration(),
    /** The saved user-set phone name, edited on Home (legacy flow only; Settings owns it with services). */
    phoneName: String = "",
    services: FieldAppServices? = null,
    platformBackHandler: FieldPlatformBackHandler = NoPlatformBackHandler,
) {
    FieldTheme {
        if (services != null) {
            FieldServicesApp(
                services,
                FieldServicesAppInputs(serviceStatus, ffiSurfaceVersion, discoveredHosts, actions, liveViewConfiguration, platformBackHandler),
            )
        } else {
            LegacyFieldHome(serviceStatus, ffiSurfaceVersion, discoveredHosts, readiness, actions, liveViewConfiguration, phoneName)
        }
    }
}

/**
 * The skeleton's single-screen flow: Home (start a run) or Live, with the
 * developer tabs behind a toggle. A chirp-lab launch (`am start --es mode
 * chirp_lab`) opens on Developer, since that run has no live picture.
 */
@Composable
private fun LegacyFieldHome(
    serviceStatus: FieldServiceStatus,
    ffiSurfaceVersion: Long,
    discoveredHosts: List<DiscoveredFieldHost>,
    readiness: FieldReadiness,
    actions: FieldAppActions,
    liveViewConfiguration: FieldLiveViewConfiguration,
    phoneName: String,
) {
    val chirpLabRunning = serviceStatus.mode == FieldServiceMode.CHIRP_LAB
    var showDeveloper by rememberSaveable(chirpLabRunning) { mutableStateOf(chirpLabRunning) }
    Surface(modifier = Modifier.fillMaxSize()) {
        Column(
            modifier = Modifier.fieldScreenInsetsPadding().verticalScroll(rememberScrollState()),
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
                showDeveloper -> FieldDeveloperTools(serviceStatus, ffiSurfaceVersion, discoveredHosts, actions)
                serviceStatus.runShowsLiveScreen() -> LiveScreen(serviceStatus, liveViewConfiguration, actions)
                else -> HomeScreen(readiness, discoveredHosts, actions, phoneName)
            }
        }
    }
}
