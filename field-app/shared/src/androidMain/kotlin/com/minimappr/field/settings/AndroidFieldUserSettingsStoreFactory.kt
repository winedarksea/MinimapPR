package com.minimappr.field.settings

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import com.minimappr.field.FieldIdentityConfiguration
import com.minimappr.field.session.AndroidPhoneNamePreferences
import com.minimappr.field.session.defaultAndroidPhoneName
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import java.io.File

/**
 * Android wiring for the settings store: app-private file, the legacy
 * SharedPreferences phone name as a one-time migration source, and the
 * tidied model name as the phone-name default.
 *
 * The activity and the foreground service share a process, and DataStore
 * allows one instance per file per process, so the DataStore is held here
 * process-wide; any number of stores may be opened over it.
 */
object AndroidFieldUserSettingsStoreFactory {
    private const val SETTINGS_DIRECTORY_NAME = "datastore"
    private const val SETTINGS_FILE_NAME = "field_user_settings" + FieldUserSettingsDataStoreFactory.PREFERENCES_FILE_SUFFIX

    /** Lives as long as the process, like the DataStore it serves. */
    private val processScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    @Volatile
    private var processDataStore: DataStore<Preferences>? = null

    fun dataStore(context: Context, identityConfiguration: FieldIdentityConfiguration): DataStore<Preferences> =
        processDataStore ?: synchronized(this) {
            processDataStore ?: FieldUserSettingsDataStoreFactory.create(
                absoluteFilePath = File(File(context.applicationContext.filesDir, SETTINGS_DIRECTORY_NAME), SETTINGS_FILE_NAME).absolutePath,
                legacyPhoneNameSource = AndroidPhoneNamePreferences(context, identityConfiguration),
                scope = processScope,
            ).also { processDataStore = it }
        }

    /** Open once per process and share it: each store keeps one settings collector running for the process lifetime. */
    suspend fun open(
        context: Context,
        identityConfiguration: FieldIdentityConfiguration,
        classifierChainDefaults: FieldClassifierChainDefaults,
        validator: FieldSettingsValidator,
    ): FieldUserSettingsStore = DataStoreFieldUserSettingsStore.open(
        dataStore = dataStore(context, identityConfiguration),
        defaults = FieldUserSettingsDefaults.create(classifierChainDefaults, defaultPhoneName = defaultAndroidPhoneName()),
        validator = validator,
        scope = processScope,
    )
}
