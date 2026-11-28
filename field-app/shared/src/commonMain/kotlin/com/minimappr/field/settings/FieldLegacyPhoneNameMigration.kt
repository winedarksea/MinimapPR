package com.minimappr.field.settings

import androidx.datastore.core.DataMigration
import androidx.datastore.preferences.core.Preferences

/** The pre-settings-store saved phone name (Android SharedPreferences). */
fun interface FieldLegacyPhoneNameSource {
    /** The name the user saved, or null when they never saved one. Blank is a deliberate value. */
    fun savedPhoneNameOrNull(): String?
}

/**
 * Imports the legacy saved phone name once, then marks the import done so the
 * store is the source of truth from then on. The marker (not the phone-name
 * key) gates it: the codec removes the phone-name key whenever the name
 * equals the default, which must not re-import a stale legacy name. A phone
 * with no legacy name is not marked, so a name the not-yet-migrated Home
 * screen saves later is still picked up on the next start.
 *
 * The legacy value is left in place: callers not yet switched to the store
 * (Home, the session runner) still read it until integration moves them.
 */
internal class FieldLegacyPhoneNameMigration(private val legacyPhoneNameSource: FieldLegacyPhoneNameSource) :
    DataMigration<Preferences> {
    override suspend fun shouldMigrate(currentData: Preferences): Boolean =
        currentData[FieldUserSettingsPreferenceKeys.legacyPhoneNameMigrated] != true &&
            legacyPhoneNameSource.savedPhoneNameOrNull() != null

    override suspend fun migrate(currentData: Preferences): Preferences {
        val legacyPhoneName = legacyPhoneNameSource.savedPhoneNameOrNull() ?: return currentData
        return currentData.toMutablePreferences().apply {
            this[FieldUserSettingsPreferenceKeys.phoneName] = legacyPhoneName
            this[FieldUserSettingsPreferenceKeys.legacyPhoneNameMigrated] = true
        }.toPreferences()
    }

    override suspend fun cleanUp() = Unit
}
