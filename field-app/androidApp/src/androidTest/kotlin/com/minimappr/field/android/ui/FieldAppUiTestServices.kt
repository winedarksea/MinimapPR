package com.minimappr.field.android.ui

import com.minimappr.field.FieldIdentityConfiguration
import com.minimappr.field.models.FieldChainMemberModelState
import com.minimappr.field.models.FieldModelStore
import com.minimappr.field.models.FieldResolvedModelFile
import com.minimappr.field.settings.FieldSettingsUpdateResult
import com.minimappr.field.settings.FieldSettingsValidator
import com.minimappr.field.settings.FieldUserSettings
import com.minimappr.field.settings.FieldUserSettingsDefaults
import com.minimappr.field.settings.FieldUserSettingsStore
import com.minimappr.field.settings.RustBackedFieldSettingsValidator
import com.minimappr.field.settings.RustFieldClassifierChainDefaults
import com.minimappr.field.ui.FieldAppServices
import com.minimappr.field.ui.settings.RustClassifierChainEditor
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow

/** Same contract as the DataStore store (validate the whole value, save only when clean), in memory. */
class InMemoryFieldUserSettingsStore(initial: FieldUserSettings, private val validator: FieldSettingsValidator) : FieldUserSettingsStore {
    private val mutableSettings = MutableStateFlow(initial)
    override val settings: StateFlow<FieldUserSettings> = mutableSettings

    override suspend fun update(transform: (FieldUserSettings) -> FieldUserSettings): FieldSettingsUpdateResult {
        val candidate = transform(mutableSettings.value)
        val violations = validator.validate(candidate)
        if (violations.isNotEmpty()) return FieldSettingsUpdateResult.Rejected(violations)
        mutableSettings.value = candidate
        return FieldSettingsUpdateResult.Applied(candidate)
    }
}

/** No models anywhere: UI tests never load or download one. */
class NoModelsFieldModelStore : FieldModelStore {
    override val members: StateFlow<List<FieldChainMemberModelState>> = MutableStateFlow(emptyList())
    val downloadRequests = mutableListOf<String>()

    override fun startDownload(memberId: String) {
        downloadRequests += memberId
    }

    override fun cancelDownload(memberId: String) = Unit
    override suspend fun delete(memberId: String) = Unit
    override fun resolvedFile(memberId: String, fileName: String): FieldResolvedModelFile? = null
}

/** Test name shown on the Wi-Fi invite card; also proves the card reads the saved phone name. */
const val UI_TEST_PHONE_NAME = "Test Pixel"

/**
 * [FieldAppServices] with the fake coordinator, an in-memory settings store
 * on the real defaults, and the real Rust validator and chain editor, so a
 * toggle in Settings writes a real chain document.
 */
fun fieldAppUiTestServices(sessionEntry: FakeSessionEntryCoordinator): Pair<FieldAppServices, InMemoryFieldUserSettingsStore> {
    val validator = RustBackedFieldSettingsValidator(FieldIdentityConfiguration())
    val settingsStore = InMemoryFieldUserSettingsStore(FieldUserSettingsDefaults.create(RustFieldClassifierChainDefaults, UI_TEST_PHONE_NAME), validator)
    val services = FieldAppServices(
        sessionEntry = sessionEntry,
        settingsStore = settingsStore,
        modelStore = NoModelsFieldModelStore(),
        settingsValidator = validator,
        classifierChainEditor = RustClassifierChainEditor,
        appVersionText = "ui-test",
    )
    return services to settingsStore
}
