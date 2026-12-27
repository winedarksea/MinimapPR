@file:OptIn(ExperimentalTestApi::class)

package com.minimappr.field.ui.start

import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.LocalSaveableStateRegistry
import androidx.compose.runtime.saveable.SaveableStateRegistry
import androidx.compose.runtime.setValue
import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import com.minimappr.field.heard.HeardSessionKeeper
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.settings.FieldUserSettings
import com.minimappr.field.ui.FieldApp
import com.minimappr.field.ui.FieldAppActions
import com.minimappr.field.ui.FieldAppServices
import com.minimappr.field.ui.settings.FakeClassifierChainEditor
import com.minimappr.field.ui.settings.FakeFieldModelStore
import com.minimappr.field.ui.settings.FakeFieldSettingsValidator
import com.minimappr.field.ui.settings.FakeFieldUserSettingsStore
import com.minimappr.field.ui.settings.FieldSettingsTestFixtures

internal const val TEST_RELAY_ADDRESS = "https://relay.example.org"

internal fun settingsWithRelay(relayUrl: String?): FieldUserSettings =
    FieldSettingsTestFixtures.settings().let { it.copy(device = it.device.copy(relayUrl = relayUrl)) }

internal fun startFlowTestServices(
    coordinator: FakeSessionEntryCoordinator,
    relayUrl: String?,
    heardSessions: HeardSessionKeeper = HeardSessionKeeper(),
    validator: FakeFieldSettingsValidator = FakeFieldSettingsValidator(),
): FieldAppServices {
    return FieldAppServices(
        sessionEntry = coordinator,
        settingsStore = FakeFieldUserSettingsStore(settingsWithRelay(relayUrl), validator),
        modelStore = FakeFieldModelStore(),
        settingsValidator = validator,
        classifierChainEditor = FakeClassifierChainEditor(),
        appVersionText = "ui-test",
        heardSessions = heardSessions,
    )
}

/** The whole app, with a stand-in for activity recreation: saved state survives, everything else is built anew. */
internal class StartFlowUiHarness(
    private val test: ComposeUiTest,
    private val services: FieldAppServices,
    /** What the app is drawn in, such as a theme. */
    private val surroundings: @Composable (app: @Composable () -> Unit) -> Unit = { it() },
) {
    private var handledBack: (() -> Unit)? = null

    var serviceStatus by mutableStateOf(FieldServiceStatus())
    private var savedState by mutableStateOf(SaveableStateRegistry(null) { true })
    private var isShown by mutableStateOf(true)

    init {
        test.setContent {
            if (isShown) {
                CompositionLocalProvider(LocalSaveableStateRegistry provides savedState) {
                    surroundings {
                        FieldApp(serviceStatus, ffiSurfaceVersion = 0, discoveredHosts = emptyList(), actions = FieldAppActions(), services = services,
                            platformBackHandler = { enabled, onBack -> SideEffect { handledBack = onBack.takeIf { enabled } } })
                    }
                }
            }
        }
    }

    /** The phone's own Back gesture or button. */
    fun systemBack() {
        test.runOnIdle { checkNotNull(handledBack) { "the app leaves Back to Android here" }() }
        test.waitForIdle()
    }

    /** Everything Android would keep for a new activity. */
    fun savedStateText(): String = test.runOnIdle { savedState.performSave() }.toString()

    fun rotate() {
        val saved = test.runOnIdle { savedState.performSave() }
        isShown = false
        test.waitForIdle()
        savedState = SaveableStateRegistry(saved) { true }
        isShown = true
        test.waitForIdle()
    }
}
