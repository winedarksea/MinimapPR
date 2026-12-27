package com.minimappr.field.ui.start

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import com.minimappr.field.permissions.FieldRuntimePermission
import com.minimappr.field.ui.FieldAppServices
import com.minimappr.field.ui.FieldDeveloperTools
import com.minimappr.field.ui.FieldPlatformBackHandler
import com.minimappr.field.ui.FieldScreen
import com.minimappr.field.ui.ROW_SPACING
import com.minimappr.field.ui.components.FieldScreenScaffold
import com.minimappr.field.ui.components.FieldTopBarBack
import com.minimappr.field.ui.permissions.FieldPermissionSettingsSection
import com.minimappr.field.ui.settings.FieldSettingsController
import com.minimappr.field.ui.settings.FieldSettingsNavigation
import com.minimappr.field.ui.settings.FieldSettingsRoute
import com.minimappr.field.ui.settings.FieldSettingsSoundCategoriesSection
import com.minimappr.field.ui.settings.FieldSettingsUserFacingText

/**
 * Settings, with a controller that lives while the route is shown (its
 * scope is the composable's). Session-wide settings follow the
 * coordinator's authority, so a joiner sees the host's values read-only.
 */
@Composable
internal fun FieldSettingsDestination(
    services: FieldAppServices,
    platformBackHandler: FieldPlatformBackHandler,
    onBack: () -> Unit,
    onOpenChirpLab: () -> Unit,
    onOpenSyncStatus: () -> Unit,
) {
    val controller = rememberFieldSettingsController(services)
    val settings by services.settingsStore.settings.collectAsState()
    val flagsUnusualBirds = settings.device.flagRegionallyUnusualSpecies
    var flaggedUnusualBirdsBefore by remember { mutableStateOf(flagsUnusualBirds) }
    LaunchedEffect(flagsUnusualBirds) {
        // Only on switching it on here: it is on by default, and opening Settings asks nothing.
        if (flagsUnusualBirds && !flaggedUnusualBirdsBefore) services.permissions.askBecauseFeatureWasSwitchedOn(FieldRuntimePermission.LOCATION)
        flaggedUnusualBirdsBefore = flagsUnusualBirds
    }
    val saveAndLeave = { controller.leave(onBack) }
    platformBackHandler(true, saveAndLeave)
    FieldSettingsRoute(
        controller,
        FieldSettingsNavigation(
            onBack = saveAndLeave,
            // They replace this screen too, and typed text with it.
            onOpenChirpLab = { controller.leave(onOpenChirpLab) },
            onOpenSyncStatus = { controller.leave(onOpenSyncStatus) },
        ),
        permissionsSection = { FieldPermissionSettingsSection(services.permissions, settings.session.reportableSoundCategories.toSet()) },
    )
}

/** Which sounds to report, one tap from Start: the same choice as in Settings. */
@Composable
internal fun SoundChoiceDestination(services: FieldAppServices, onBack: () -> Unit) {
    val controller = rememberFieldSettingsController(services)
    val state by controller.state.collectAsState()
    FieldScreenScaffold(
        title = FieldSettingsUserFacingText.SOUND_CATEGORIES_SECTION,
        screenTestTag = StartFlowTestTags.SOUND_CHOICE_SCREEN,
        back = FieldTopBarBack(onBack, StartFlowTestTags.SOUND_CHOICE_BACK),
    ) { FieldSettingsSoundCategoriesSection(state.soundCategories, controller::onIntent, forChoosingOnly = true) }
}

@Composable
private fun rememberFieldSettingsController(services: FieldAppServices): FieldSettingsController {
    val scope = rememberCoroutineScope()
    return remember(services, scope) {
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
}

/** The legacy developer tabs on a themed, inset, scrolling surface; [onBack] null when back is the platform's. */
@Composable
internal fun FieldDeveloperToolsDestination(inputs: FieldServicesAppInputs, initialScreen: FieldScreen, onBack: (() -> Unit)?) {
    FieldScreenScaffold(
        title = FieldSettingsUserFacingText.DEVELOPER_TOOLS,
        screenTestTag = StartFlowTestTags.DEVELOPER_TOOLS_SCREEN,
        back = onBack?.let { FieldTopBarBack(it, StartFlowTestTags.DEVELOPER_TOOLS_BACK) },
    ) {
        Column(verticalArrangement = Arrangement.spacedBy(ROW_SPACING)) {
            FieldDeveloperTools(inputs.serviceStatus, inputs.ffiSurfaceVersion, inputs.discoveredHosts, inputs.actions, initialScreen)
        }
    }
}
