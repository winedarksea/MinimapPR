package com.minimappr.field.settings

import com.minimappr.field.ffi.FieldMeshTuning
import com.minimappr.field.ffi.defaultFieldMeshTuning

/**
 * Defaults equal today's launch behaviour: session and chirp values come
 * straight from the FFI `default_field_mesh_tuning()` (the same tuning a
 * launch with no overrides uses), so a fresh install changes nothing.
 */
object FieldUserSettingsDefaults {
    /** No compile-time default exists yet; mobile-data downloads stay opt-in. */
    private const val ALLOW_MODEL_DOWNLOAD_ON_METERED_NETWORK_BY_DEFAULT = false

    /** Flagging only mutes and re-sorts; nothing is hidden, so it is on by default. */
    private const val FLAG_REGIONALLY_UNUSUAL_SPECIES_BY_DEFAULT = true

    fun create(
        classifierChainDefaults: FieldClassifierChainDefaults,
        defaultPhoneName: String,
        meshTuningDefaults: FieldMeshTuning = defaultFieldMeshTuning(),
    ): FieldUserSettings = FieldUserSettings(
        session = FieldSessionPreferences(
            scheduleMode = meshTuningDefaults.scheduleMode,
            periodicRoundIntervalMs = meshTuningDefaults.periodicRoundIntervalMs.toLong(),
            scheduleLeadTimeMs = meshTuningDefaults.scheduleLeadTimeMs.toLong(),
            slotDurationMs = meshTuningDefaults.slotDurationMs.toLong(),
            waveform = meshTuningDefaults.waveform,
            airTemperatureC = meshTuningDefaults.airTemperatureC,
            classifierChainJson = classifierChainDefaults.defaultClassifierChainJson(),
            reportableSoundCategories = DEFAULT_REPORTABLE_SOUND_CATEGORIES,
        ),
        device = FieldDevicePreferences(
            phoneName = defaultPhoneName,
            chirpPeakDbfs = meshTuningDefaults.chirpPeakDbfs,
            chirpOutputChannel = meshTuningDefaults.chirpOutputChannel,
            captureSourceWireName = null,
            allowModelDownloadOnMeteredNetwork = ALLOW_MODEL_DOWNLOAD_ON_METERED_NETWORK_BY_DEFAULT,
            relayUrl = null,
            flagRegionallyUnusualSpecies = FLAG_REGIONALLY_UNUSUAL_SPECIES_BY_DEFAULT,
            lastKnownLocation = null,
        ),
    )
}

/**
 * Settings onto a mesh tuning. Fields the user cannot set (the coarse
 * schedule uncertainty) keep [baseTuning]'s value. Callers validate first:
 * a negative duration would wrap on the unsigned conversion.
 */
fun FieldUserSettings.toFieldMeshTuning(baseTuning: FieldMeshTuning = defaultFieldMeshTuning()): FieldMeshTuning =
    baseTuning.copy(
        scheduleMode = session.scheduleMode,
        periodicRoundIntervalMs = session.periodicRoundIntervalMs.toULong(),
        scheduleLeadTimeMs = session.scheduleLeadTimeMs.toULong(),
        slotDurationMs = session.slotDurationMs.toULong(),
        waveform = session.waveform,
        airTemperatureC = session.airTemperatureC,
        chirpOutputChannel = device.chirpOutputChannel,
        chirpPeakDbfs = device.chirpPeakDbfs,
    )
