package com.minimappr.field.settings

import androidx.datastore.core.DataMigration
import androidx.datastore.core.DataStore
import androidx.datastore.core.handlers.ReplaceFileCorruptionHandler
import androidx.datastore.preferences.core.PreferenceDataStoreFactory
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.emptyPreferences
import kotlinx.coroutines.CoroutineScope
import okio.Path.Companion.toPath

object FieldUserSettingsDataStoreFactory {
    /** DataStore requires this suffix for Preferences files. */
    const val PREFERENCES_FILE_SUFFIX = ".preferences_pb"

    /**
     * Only one DataStore may be active per file in a process (DataStore throws
     * otherwise); callers keep the returned instance process-wide. A corrupt
     * file is replaced with empty preferences, i.e. every setting back to its
     * default, rather than leaving the app unable to start.
     */
    fun create(
        absoluteFilePath: String,
        legacyPhoneNameSource: FieldLegacyPhoneNameSource?,
        scope: CoroutineScope,
    ): DataStore<Preferences> {
        require(absoluteFilePath.endsWith(PREFERENCES_FILE_SUFFIX)) { "settings file must end with $PREFERENCES_FILE_SUFFIX" }
        val migrations: List<DataMigration<Preferences>> = listOfNotNull(legacyPhoneNameSource?.let(::FieldLegacyPhoneNameMigration))
        return PreferenceDataStoreFactory.createWithPath(
            corruptionHandler = ReplaceFileCorruptionHandler { emptyPreferences() },
            migrations = migrations,
            scope = scope,
            produceFile = { absoluteFilePath.toPath() },
        )
    }
}
