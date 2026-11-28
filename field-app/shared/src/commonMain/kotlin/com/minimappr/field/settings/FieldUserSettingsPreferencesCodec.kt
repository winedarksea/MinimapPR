package com.minimappr.field.settings

import androidx.datastore.preferences.core.MutablePreferences
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.doublePreferencesKey
import androidx.datastore.preferences.core.longPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import com.minimappr.field.chirplab.ChirpLabWireNames
import com.minimappr.field.ffi.FieldChirpScheduleMode
import com.minimappr.field.ffi.FieldChirpWaveformSpec

/** Preference key names. `session_` / `device_` prefixes keep the two scopes apart on disk. */
internal object FieldUserSettingsPreferenceKeys {
    val scheduleMode = stringPreferencesKey("session_schedule_mode")
    val periodicRoundIntervalMs = longPreferencesKey("session_periodic_round_interval_ms")
    val scheduleLeadTimeMs = longPreferencesKey("session_schedule_lead_time_ms")
    val slotDurationMs = longPreferencesKey("session_slot_duration_ms")
    val waveformKind = stringPreferencesKey("session_waveform_kind")
    val waveformBandLowHz = doublePreferencesKey("session_waveform_band_low_hz")
    val waveformBandHighHz = doublePreferencesKey("session_waveform_band_high_hz")
    val waveformDurationS = doublePreferencesKey("session_waveform_duration_s")
    val airTemperatureC = doublePreferencesKey("session_air_temperature_c")
    val classifierChainJson = stringPreferencesKey("session_classifier_chain_json")

    val phoneName = stringPreferencesKey("device_phone_name")
    val chirpPeakDbfs = doublePreferencesKey("device_chirp_peak_dbfs")
    val chirpOutputChannel = stringPreferencesKey("device_chirp_output_channel")
    val captureSourceWireName = stringPreferencesKey("device_capture_source")
    val allowModelDownloadOnMeteredNetwork = booleanPreferencesKey("device_allow_model_download_on_metered_network")
    val relayUrl = stringPreferencesKey("device_relay_url")

    /** Set once the SharedPreferences phone name has been imported; never re-imported after. */
    val legacyPhoneNameMigrated = booleanPreferencesKey("migration_legacy_phone_name_done")
}

/** Persistent names for the schedule mode (stable across FFI enum renames). */
internal object FieldScheduleModeWireNames {
    private const val PERIODIC = "periodic"
    private const val SILENT_UNTIL_NEEDED = "silent_until_needed"

    fun name(mode: FieldChirpScheduleMode): String = when (mode) {
        FieldChirpScheduleMode.PERIODIC -> PERIODIC
        FieldChirpScheduleMode.SILENT_UNTIL_NEEDED -> SILENT_UNTIL_NEEDED
    }

    fun mode(name: String?): FieldChirpScheduleMode? = when (name) {
        PERIODIC -> FieldChirpScheduleMode.PERIODIC
        SILENT_UNTIL_NEEDED -> FieldChirpScheduleMode.SILENT_UNTIL_NEEDED
        else -> null
    }
}

/**
 * Only values that differ from [defaults] are stored: an untouched setting
 * follows the build's default, so a new default (e.g. a retuned interval or
 * a chain with a new model) reaches users who never changed it.
 *
 * A stored enum name this build does not know (written by a newer build,
 * then downgraded) reads as unset; the next save rewrites it.
 */
internal class FieldUserSettingsPreferencesCodec(private val defaults: FieldUserSettings) {
    private val keys = FieldUserSettingsPreferenceKeys

    init {
        val device = defaults.device
        require(device.chirpOutputChannel == null && device.captureSourceWireName == null && device.relayUrl == null) {
            "nullable settings must default to null: an absent key is how null is stored"
        }
    }

    fun decode(preferences: Preferences): FieldUserSettings {
        val session = defaults.session
        val device = defaults.device
        val defaultWaveform = session.waveform
        return FieldUserSettings(
            session = FieldSessionPreferences(
                scheduleMode = FieldScheduleModeWireNames.mode(preferences[keys.scheduleMode]) ?: session.scheduleMode,
                periodicRoundIntervalMs = preferences[keys.periodicRoundIntervalMs] ?: session.periodicRoundIntervalMs,
                scheduleLeadTimeMs = preferences[keys.scheduleLeadTimeMs] ?: session.scheduleLeadTimeMs,
                slotDurationMs = preferences[keys.slotDurationMs] ?: session.slotDurationMs,
                waveform = FieldChirpWaveformSpec(
                    kind = ChirpLabWireNames.waveformKind(preferences[keys.waveformKind]) ?: defaultWaveform.kind,
                    bandLowHz = preferences[keys.waveformBandLowHz] ?: defaultWaveform.bandLowHz,
                    bandHighHz = preferences[keys.waveformBandHighHz] ?: defaultWaveform.bandHighHz,
                    durationS = preferences[keys.waveformDurationS] ?: defaultWaveform.durationS,
                ),
                airTemperatureC = preferences[keys.airTemperatureC] ?: session.airTemperatureC,
                classifierChainJson = preferences[keys.classifierChainJson] ?: session.classifierChainJson,
            ),
            device = FieldDevicePreferences(
                phoneName = preferences[keys.phoneName] ?: device.phoneName,
                chirpPeakDbfs = preferences[keys.chirpPeakDbfs] ?: device.chirpPeakDbfs,
                chirpOutputChannel = ChirpLabWireNames.channel(preferences[keys.chirpOutputChannel]) ?: device.chirpOutputChannel,
                captureSourceWireName = preferences[keys.captureSourceWireName] ?: device.captureSourceWireName,
                allowModelDownloadOnMeteredNetwork = preferences[keys.allowModelDownloadOnMeteredNetwork]
                    ?: device.allowModelDownloadOnMeteredNetwork,
                relayUrl = preferences[keys.relayUrl] ?: device.relayUrl,
            ),
        )
    }

    fun encode(settings: FieldUserSettings, preferences: MutablePreferences) {
        val session = settings.session
        val defaultSession = defaults.session
        preferences.storeIfChanged(keys.scheduleMode, FieldScheduleModeWireNames.name(session.scheduleMode),
            FieldScheduleModeWireNames.name(defaultSession.scheduleMode))
        preferences.storeIfChanged(keys.periodicRoundIntervalMs, session.periodicRoundIntervalMs, defaultSession.periodicRoundIntervalMs)
        preferences.storeIfChanged(keys.scheduleLeadTimeMs, session.scheduleLeadTimeMs, defaultSession.scheduleLeadTimeMs)
        preferences.storeIfChanged(keys.slotDurationMs, session.slotDurationMs, defaultSession.slotDurationMs)
        preferences.storeIfChanged(keys.waveformKind, ChirpLabWireNames.waveformKindName(session.waveform.kind),
            ChirpLabWireNames.waveformKindName(defaultSession.waveform.kind))
        preferences.storeIfChanged(keys.waveformBandLowHz, session.waveform.bandLowHz, defaultSession.waveform.bandLowHz)
        preferences.storeIfChanged(keys.waveformBandHighHz, session.waveform.bandHighHz, defaultSession.waveform.bandHighHz)
        preferences.storeIfChanged(keys.waveformDurationS, session.waveform.durationS, defaultSession.waveform.durationS)
        preferences.storeIfChanged(keys.airTemperatureC, session.airTemperatureC, defaultSession.airTemperatureC)
        preferences.storeIfChanged(keys.classifierChainJson, session.classifierChainJson, defaultSession.classifierChainJson)

        val device = settings.device
        val defaultDevice = defaults.device
        preferences.storeIfChanged(keys.phoneName, device.phoneName, defaultDevice.phoneName)
        preferences.storeIfChanged(keys.chirpPeakDbfs, device.chirpPeakDbfs, defaultDevice.chirpPeakDbfs)
        preferences.storeIfChanged(keys.chirpOutputChannel, device.chirpOutputChannel?.let(ChirpLabWireNames::channelName),
            defaultDevice.chirpOutputChannel?.let(ChirpLabWireNames::channelName))
        preferences.storeIfChanged(keys.captureSourceWireName, device.captureSourceWireName, defaultDevice.captureSourceWireName)
        preferences.storeIfChanged(keys.allowModelDownloadOnMeteredNetwork, device.allowModelDownloadOnMeteredNetwork,
            defaultDevice.allowModelDownloadOnMeteredNetwork)
        preferences.storeIfChanged(keys.relayUrl, device.relayUrl, defaultDevice.relayUrl)
    }

    /**
     * Nullable settings all default to null, so "null = absent key" is
     * unambiguous; a non-null default with a null value would not round-trip.
     */
    private fun <T : Any> MutablePreferences.storeIfChanged(key: Preferences.Key<T>, value: T?, defaultValue: T?) {
        if (value == null || value == defaultValue) remove(key) else set(key, value)
    }
}
