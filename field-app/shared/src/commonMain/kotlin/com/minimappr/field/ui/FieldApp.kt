package com.minimappr.field.ui

import androidx.compose.runtime.Composable
import androidx.compose.ui.unit.dp
import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.DiscoveredFieldHost
import com.minimappr.field.ui.start.FieldServicesApp
import com.minimappr.field.ui.start.FieldServicesAppInputs
import com.minimappr.field.ui.theme.FieldTheme

internal val ROW_SPACING = 8.dp

/** Test tags the instrumented tests look up (developer tools, reached through Settings > About). */
object FieldAppTestTags {
    const val SERVICE_STATE = "field-service-state"
    const val FFI_VERSION = "field-ffi-version"
    const val START_CAPTURE = "field-start-capture"
    const val STOP_CAPTURE = "field-stop-capture"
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
 * Root: the Start flow driven by the shell's [services] (session-entry
 * coordinator, stores, chain editor): Start / Join / Host / Solo, Settings
 * with developer tools under About, Preparing / Failed, and Live with the
 * Invite card. [discoveredHosts] (raw NSD rows) feed only the Session
 * developer tab.
 */
@Composable
fun FieldApp(
    serviceStatus: FieldServiceStatus,
    ffiSurfaceVersion: Long,
    discoveredHosts: List<DiscoveredFieldHost>,
    actions: FieldAppActions,
    services: FieldAppServices,
    liveViewConfiguration: FieldLiveViewConfiguration = FieldLiveViewConfiguration(),
    platformBackHandler: FieldPlatformBackHandler = NoPlatformBackHandler,
) {
    FieldTheme {
        FieldServicesApp(
            services,
            FieldServicesAppInputs(serviceStatus, ffiSurfaceVersion, discoveredHosts, actions, liveViewConfiguration, platformBackHandler),
        )
    }
}
