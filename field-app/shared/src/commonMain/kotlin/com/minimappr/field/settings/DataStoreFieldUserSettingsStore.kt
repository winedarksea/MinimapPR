package com.minimappr.field.settings

import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.edit
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.stateIn

/** [FieldUserSettingsStore] on a Preferences DataStore (one file, both scopes). */
class DataStoreFieldUserSettingsStore private constructor(
    private val dataStore: DataStore<Preferences>,
    private val codec: FieldUserSettingsPreferencesCodec,
    private val validator: FieldSettingsValidator,
    override val settings: StateFlow<FieldUserSettings>,
) : FieldUserSettingsStore {

    override suspend fun update(transform: (FieldUserSettings) -> FieldUserSettings): FieldSettingsUpdateResult {
        lateinit var result: FieldSettingsUpdateResult
        // edit() serialises writers and hands each the latest stored value, so concurrent
        // updates compose instead of overwriting each other. A rejected edit leaves the
        // preferences untouched, which DataStore treats as "no write".
        dataStore.edit { preferences ->
            val proposed = transform(codec.decode(preferences))
            val violations = validator.validate(proposed)
            result = if (violations.isEmpty()) {
                codec.encode(proposed, preferences)
                FieldSettingsUpdateResult.Applied(proposed)
            } else {
                FieldSettingsUpdateResult.Rejected(violations)
            }
        }
        return result
    }

    companion object {
        /**
         * Suspends until the file has been read (and migrated), so [settings]
         * never shows defaults in place of saved values. [scope] owns the
         * settings flow and must outlive every reader.
         */
        suspend fun open(
            dataStore: DataStore<Preferences>,
            defaults: FieldUserSettings,
            validator: FieldSettingsValidator,
            scope: CoroutineScope,
        ): DataStoreFieldUserSettingsStore {
            val codec = FieldUserSettingsPreferencesCodec(defaults)
            val settings = dataStore.data.map(codec::decode).distinctUntilChanged().stateIn(scope)
            return DataStoreFieldUserSettingsStore(dataStore, codec, validator, settings)
        }
    }
}
