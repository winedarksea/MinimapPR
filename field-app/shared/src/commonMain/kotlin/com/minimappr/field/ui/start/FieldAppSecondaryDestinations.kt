package com.minimappr.field.ui.start

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import com.minimappr.field.permissions.FieldRuntimePermission
import com.minimappr.field.ui.FieldAppServices
import com.minimappr.field.ui.FieldDeveloperTools
import com.minimappr.field.ui.FieldScreen
import com.minimappr.field.ui.ROW_SPACING
import com.minimappr.field.ui.permissions.FieldPermissionSettingsSection
import com.minimappr.field.ui.settings.FieldSettingsController
import com.minimappr.field.ui.settings.FieldSettingsNavigation
import com.minimappr.field.ui.settings.FieldSettingsRoute
import com.minimappr.field.ui.theme.FieldSpacing
import com.minimappr.field.ui.theme.fieldScreenInsetsPadding

/**
 * Settings, with a controller that lives while the route is shown (its
 * scope is this composable's). Session-wide settings follow the
 * coordinator's authority, so a joiner sees the host's values read-only.
 */
@Composable
internal fun FieldSettingsDestination(
    services: FieldAppServices,
    onBack: () -> Unit,
    onOpenChirpLab: () -> Unit,
    onOpenSyncStatus: () -> Unit,
) {
    val scope = rememberCoroutineScope()
    val controller = remember(services, scope) {
        FieldSettingsController(
            settingsStore = services.settingsStore,
            modelStore = services.modelStore,
            chainEditor = services.classifierChainEditor,
            validator = services.settingsValidator,
            sessionAuthority = services.sessionEntry.settingsAuthority,
            appVersionText = services.appVersionText,
            scope = scope,
        )
    }
    val settings by services.settingsStore.settings.collectAsState()
    val flagsUnusualBirds = settings.device.flagRegionallyUnusualSpecies
    var flaggedUnusualBirdsBefore by remember { mutableStateOf(flagsUnusualBirds) }
    LaunchedEffect(flagsUnusualBirds) {
        // Only on switching it on here: it is on by default, and opening Settings asks nothing.
        if (flagsUnusualBirds && !flaggedUnusualBirdsBefore) services.permissions.askBecauseFeatureWasSwitchedOn(FieldRuntimePermission.LOCATION)
        flaggedUnusualBirdsBefore = flagsUnusualBirds
    }
    FieldSettingsRoute(
        controller,
        FieldSettingsNavigation(onBack = onBack, onOpenChirpLab = onOpenChirpLab, onOpenSyncStatus = onOpenSyncStatus),
        permissionsSection = { FieldPermissionSettingsSection(services.permissions) },
    )
}

/** The legacy developer tabs on a themed, inset, scrolling surface; [onBack] null when back is the platform's. */
@Composable
internal fun FieldDeveloperToolsDestination(inputs: FieldServicesAppInputs, initialScreen: FieldScreen, onBack: (() -> Unit)?) {
    Surface(modifier = Modifier.fillMaxSize()) {
        Column(
            modifier = Modifier.fieldScreenInsetsPadding().verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(ROW_SPACING),
        ) {
            onBack?.let {
                TextButton(
                    onClick = it,
                    modifier = Modifier.heightIn(min = FieldSpacing.minimumTouchTarget).testTag(StartFlowTestTags.DEVELOPER_TOOLS_BACK),
                ) { Text("← Back") }
            }
            FieldDeveloperTools(inputs.serviceStatus, inputs.ffiSurfaceVersion, inputs.discoveredHosts, inputs.actions, initialScreen)
        }
    }
}
