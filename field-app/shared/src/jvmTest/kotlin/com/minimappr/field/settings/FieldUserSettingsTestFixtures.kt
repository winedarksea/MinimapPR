package com.minimappr.field.settings

import com.minimappr.field.ffi.defaultFieldPhoneClassifierChainJson
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import com.minimappr.field.FieldIdentityConfiguration
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.first
import java.io.File
import java.nio.file.Files

internal const val TEST_DEFAULT_PHONE_NAME = "Pixel 7a"

/** Injectable chain defaults; the default value is the real Rust default chain so the Rust validator accepts it. */
internal class FakeFieldClassifierChainDefaults(
    private val chainJson: String = defaultFieldPhoneClassifierChainJson(),
) : FieldClassifierChainDefaults {
    override fun defaultClassifierChainJson(): String = chainJson
}

internal class FakeFieldLegacyPhoneNameSource(var savedPhoneName: String?) : FieldLegacyPhoneNameSource {
    override fun savedPhoneNameOrNull(): String? = savedPhoneName
}

internal fun testFieldUserSettingsDefaults(): FieldUserSettings =
    FieldUserSettingsDefaults.create(FakeFieldClassifierChainDefaults(), TEST_DEFAULT_PHONE_NAME)

/**
 * One open DataStore + store over a temp file. [close] waits for the
 * DataStore scope to finish so the same file can be reopened (DataStore
 * allows one active instance per file per process).
 */
internal class OpenFieldUserSettingsStore private constructor(
    val store: DataStoreFieldUserSettingsStore,
    val dataStore: DataStore<Preferences>,
    private val dataStoreJob: Job,
) {
    suspend fun rawPreferences(): Map<Preferences.Key<*>, Any> = dataStore.data.first().asMap()

    suspend fun close() = dataStoreJob.cancelAndJoin()

    companion object {
        suspend fun open(
            settingsFile: File,
            legacyPhoneNameSource: FieldLegacyPhoneNameSource? = null,
            validator: FieldSettingsValidator = RustBackedFieldSettingsValidator(FieldIdentityConfiguration()),
        ): OpenFieldUserSettingsStore {
            val dataStoreJob = SupervisorJob()
            val scope = CoroutineScope(dataStoreJob + Dispatchers.IO)
            val dataStore = FieldUserSettingsDataStoreFactory.create(settingsFile.absolutePath, legacyPhoneNameSource, scope)
            val store = DataStoreFieldUserSettingsStore.open(dataStore, testFieldUserSettingsDefaults(), validator, scope)
            return OpenFieldUserSettingsStore(store, dataStore, dataStoreJob)
        }
    }
}

internal fun temporaryFieldUserSettingsFile(): File =
    File(Files.createTempDirectory("field_user_settings_test").toFile(), "settings" + FieldUserSettingsDataStoreFactory.PREFERENCES_FILE_SUFFIX)
