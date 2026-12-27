package com.minimappr.field.session

import com.minimappr.field.ffi.FieldChirpScheduleMode
import com.minimappr.field.ffi.FieldChirpWaveformKind
import com.minimappr.field.ffi.FieldMeshTuning
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.ffi.FieldStereoChannel
import com.minimappr.field.ffi.defaultFieldMeshTuning
import com.minimappr.field.session.entry.SessionTransportKind

enum class SessionLaunchRole(val wireName: String) {
    HOST("host"),
    JOIN("join"),

    /** CAPTURE mode: a one-phone host with no transport and no scheduled chirps. */
    SOLO_CAPTURE("solo"),
    ;

    companion object {
        fun fromWireName(name: String?): SessionLaunchRole? = entries.firstOrNull { it.wireName.equals(name, ignoreCase = true) }
    }
}

/** Which speaker plays the chirps: the per-model table, or a fixed channel. */
sealed interface SessionChirpOutputChannelChoice {
    data object ModelDefault : SessionChirpOutputChannelChoice
    data class Fixed(val channel: FieldStereoChannel) : SessionChirpOutputChannelChoice
}

/**
 * Optional chirp/schedule overrides on top of `default_field_mesh_tuning()`.
 * Null = keep the FFI default, so a scripted launch that names nothing runs
 * exactly what it ran before settings existed. The UI path fills every field
 * from the saved settings ([sessionLaunchParametersFromSettings]).
 */
data class SessionChirpOverrides(
    val scheduleMode: FieldChirpScheduleMode? = null,
    val slotDurationMilliseconds: Long? = null,
    val waveformKind: FieldChirpWaveformKind? = null,
    val bandLowHz: Double? = null,
    val bandHighHz: Double? = null,
    val chirpDurationSeconds: Double? = null,
    val chirpPeakDbfs: Double? = null,
    val outputChannel: SessionChirpOutputChannelChoice? = null,
)

/**
 * Session launch (am start `--es mode session ...` or the UI). The service
 * builds the run from this alone and never reads the settings store, so
 * scripted runs keep the FFI defaults unless their extras say otherwise.
 * A joiner adopts the host's session settings over the wire (protocol
 * minor 4) before ranging, so only the host's chirp values matter.
 *
 * Nothing here is validated on construction: a launch intent must always
 * parse, and the runner reports a missing relay URL or join code as a typed
 * `SessionEntryFailure` (visible in `SESSION_ENTRY`).
 */
data class SessionLaunchParameters(
    val role: SessionLaunchRole,
    /** "ip:port" typed or from the launch intent; null = NSD discovery (LAN join only). */
    val hostAddress: String? = null,
    /** From NSD TXT `sid`, which every host advertises: the joiner insists on this session id. Null with a typed address. */
    val expectedSessionIdHex: String? = null,
    val airTemperatureC: Double,
    val periodicRoundIntervalMilliseconds: Int? = null,
    val scheduleLeadTimeMilliseconds: Int? = null,
    val shadowRecording: Boolean = false,
    val runId: String,
    /** LAN (WebSocket + NSD) or the cloud relay. Solo ignores it. */
    val transport: SessionTransportKind = SessionTransportKind.LOCAL_WIFI,
    /** Relay origin, e.g. `http://192.168.1.30:8787`; required for [SessionTransportKind.CLOUD_RELAY]. */
    val relayUrl: String? = null,
    /** Relay joiner: the code the host shows (`K7QX-731904`). */
    val typedJoinCode: String? = null,
    val chirpOverrides: SessionChirpOverrides = SessionChirpOverrides(),
    /** Name shown on partners' phones; null = the legacy saved name (scripted runs), blank = the phone model. */
    val displayName: String? = null,
    /** A `ChirpLabCaptureSource` wire name; null = the normal capture-source preference chain. */
    val captureSourceWireName: String? = null,
    /** Full shared-schema chain document (UI path: the saved chain); null = the Rust default phone chain. */
    val classifierChainJson: String? = null,
    /**
     * `models` extra: exactly these chain members are switched on (member ids
     * `birdnet,yamnet,drone_head` or model ids `3,4,5`); null = the chain as
     * given. Resolved by [effectiveClassifierChainJson].
     */
    val enabledClassifierMembers: List<String>? = null,
    /**
     * What the session reports (UI path: the saved selection; scripts: the
     * `sound_categories` extra); null = derived, see
     * [effectiveReportableSoundCategories].
     */
    val reportableSoundCategories: List<FieldReportableSoundCategory>? = null,
) {
    /** The transport the runner actually opens: solo has none. */
    val effectiveTransport: SessionTransportKind? get() = if (role == SessionLaunchRole.SOLO_CAPTURE) null else transport

    fun meshTuning(): FieldMeshTuning {
        val defaults = defaultFieldMeshTuning()
        val chirp = chirpOverrides
        return defaults.copy(
            scheduleMode = if (role == SessionLaunchRole.SOLO_CAPTURE) {
                FieldChirpScheduleMode.SILENT_UNTIL_NEEDED
            } else {
                chirp.scheduleMode ?: defaults.scheduleMode
            },
            periodicRoundIntervalMs = periodicRoundIntervalMilliseconds?.toULong() ?: defaults.periodicRoundIntervalMs,
            scheduleLeadTimeMs = scheduleLeadTimeMilliseconds?.toULong() ?: defaults.scheduleLeadTimeMs,
            slotDurationMs = chirp.slotDurationMilliseconds?.toULong() ?: defaults.slotDurationMs,
            waveform = defaults.waveform.copy(
                kind = chirp.waveformKind ?: defaults.waveform.kind,
                bandLowHz = chirp.bandLowHz ?: defaults.waveform.bandLowHz,
                bandHighHz = chirp.bandHighHz ?: defaults.waveform.bandHighHz,
                durationS = chirp.chirpDurationSeconds ?: defaults.waveform.durationS,
            ),
            airTemperatureC = airTemperatureC,
            chirpPeakDbfs = chirp.chirpPeakDbfs ?: defaults.chirpPeakDbfs,
            chirpOutputChannel = when (val choice = chirp.outputChannel) {
                null -> defaults.chirpOutputChannel
                SessionChirpOutputChannelChoice.ModelDefault -> null
                is SessionChirpOutputChannelChoice.Fixed -> choice.channel
            },
        )
    }
}
