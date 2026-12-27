package com.minimappr.field.settings

import com.minimappr.field.ffi.FieldChirpScheduleMode
import com.minimappr.field.ffi.FieldChirpWaveformSpec
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.ffi.FieldStereoChannel
import com.minimappr.field.location.FieldStoredLocationFix

/**
 * Everything the user can change, split by who owns it: [session] values are
 * session-wide (the host's choice reaches joiners over the wire, so in a
 * joined session they are read-only), [device] values only ever affect this
 * phone.
 */
data class FieldUserSettings(
    val session: FieldSessionPreferences,
    val device: FieldDevicePreferences,
)

/**
 * Session-wide chirp schedule, waveform and classifier chain. Field meanings
 * match `FieldMeshTuning` (minimappr-ffi `mesh_tuning.rs`); the store holds
 * the host's preferred values, the mesh applies them per session.
 */
data class FieldSessionPreferences(
    val scheduleMode: FieldChirpScheduleMode,
    val periodicRoundIntervalMs: Long,
    val scheduleLeadTimeMs: Long,
    val slotDurationMs: Long,
    val waveform: FieldChirpWaveformSpec,
    val airTemperatureC: Double,
    /** Shared classifier-chain schema JSON; the default comes from [FieldClassifierChainDefaults]. */
    val classifierChainJson: String,
    /**
     * What the session reports, in [orderedSoundCategories] order; never
     * empty. Which chain members run follows from it at launch
     * (`effectiveClassifierChainJson`); the chain JSON keeps thresholds.
     */
    val reportableSoundCategories: List<FieldReportableSoundCategory>,
)

/** Per-phone values: never sent to other phones as settings. */
data class FieldDevicePreferences(
    /** Blank is deliberate ("no display name"): partners then show the phone model. */
    val phoneName: String,
    val chirpPeakDbfs: Double,
    /** Null = the per-model speaker table picks the channel. */
    val chirpOutputChannel: FieldStereoChannel?,
    /** A `ChirpLabCaptureSource` wire name; null = the normal capture-source preference chain. */
    val captureSourceWireName: String?,
    val allowModelDownloadOnMeteredNetwork: Boolean,
    /** Null = none set: cellular sessions are unavailable (no relay is built in). */
    val relayUrl: String?,
    /** Mute and sort below species the range model says are unlikely here this week (never hides them). */
    val flagRegionallyUnusualSpecies: Boolean,
    /** Last location fix, kept so the regional check works at the next start; null until one arrives. Not user-edited. */
    val lastKnownLocation: FieldStoredLocationFix?,
)
