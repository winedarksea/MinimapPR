package com.minimappr.field.session

import com.minimappr.field.chirplab.ChirpLabWireNames
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.session.entry.SessionTransportKind
import com.minimappr.field.settings.FieldScheduleModeWireNames
import com.minimappr.field.settings.FieldSoundCategoryWireNames

/**
 * Session-mode launch extras (`adb shell am start ... --es mode session`),
 * the laptop-script contract. Historic keys keep their meaning; every key
 * from `transport` down is additive and absent = the pre-settings behaviour.
 * The chirp keys reuse the chirp-lab names with the same meaning.
 */
object SessionLaunchExtraKeys {
    const val SESSION_ROLE = "session_role"
    const val HOST_ADDRESS = "host_address"
    const val SESSION_ID = "session_id"
    const val TEMPERATURE_C = "temperature_c"
    const val PERIODIC_MS = "periodic_ms"
    const val LEAD_MS = "lead_ms"
    const val SHADOW_WAV = "shadow_wav"
    const val RUN_ID = "run_id"

    /** `lan` (default) | `relay`. */
    const val TRANSPORT = "transport"
    /** Relay origin, e.g. `http://192.168.1.30:8787`. */
    const val RELAY_URL = "relay_url"
    /** Relay joiner: the host's code, e.g. `K7QX-731904`. */
    const val JOIN_CODE = "join_code"
    /** Comma-separated chain members to switch on (member ids or model ids); every other member off. */
    const val MODELS = "models"
    /** Full chain JSON (the UI passes the saved chain). */
    const val CLASSIFIER_CHAIN_JSON = "classifier_chain_json"
    /** `birds,drone,gunshot_explosion`; absent = derived from `models` (else birds). */
    const val SOUND_CATEGORIES = "sound_categories"
    const val DISPLAY_NAME = "display_name"
    /** `periodic` | `silent_until_needed`. */
    const val SCHEDULE = "schedule"
    const val SLOT_MS = "slot_ms"
    const val WAVEFORM = "waveform"
    const val BAND_LOW_HZ = "band_low_hz"
    const val BAND_HIGH_HZ = "band_high_hz"
    const val DURATION_S = "duration_s"
    const val LEVEL_DBFS = "level_dbfs"
    /** `left` | `right` | `both` | `model_default` (the per-model speaker table). */
    const val CHANNEL = "channel"
    /** A `ChirpLabCaptureSource` wire name. */
    const val SOURCE = "source"

    const val MODEL_DEFAULT_CHANNEL_NAME = "model_default"
}

/** Reads one raw extra (a Bundle value on Android, a map entry in tests). */
fun interface LaunchExtraValues {
    fun raw(key: String): Any?
}

/** Numeric extra whether adb sent it as --ei, --el, --ef, --ed or --es. */
fun LaunchExtraValues.number(key: String): Double? = when (val value = raw(key)) {
    // --ef 0.05 arrives as a Float; via its decimal string it stays 0.05, not 0.0500000007.
    is Float -> value.toString().toDouble()
    is Number -> value.toDouble()
    is String -> value.toDoubleOrNull()
    else -> null
}

fun LaunchExtraValues.flag(key: String): Boolean? = when (val value = raw(key)) {
    is Boolean -> value
    is String -> value.toBooleanStrictOrNull()
    else -> null
}

fun LaunchExtraValues.text(key: String): String? = raw(key) as? String

/**
 * Session parameters from extras. Unknown enum names read as absent (the
 * default), as the historic keys always did; [SessionLaunchExtraKeys.MODELS]
 * is checked against the chain only when the run starts.
 */
fun parseSessionLaunchParameters(
    extras: LaunchExtraValues,
    defaultRole: SessionLaunchRole,
    defaultAirTemperatureC: Double,
    defaultRunId: (SessionLaunchRole) -> String,
): SessionLaunchParameters {
    val role = SessionLaunchRole.fromWireName(extras.text(SessionLaunchExtraKeys.SESSION_ROLE)) ?: defaultRole
    return SessionLaunchParameters(
        role = role,
        hostAddress = extras.text(SessionLaunchExtraKeys.HOST_ADDRESS)?.takeIf { it.isNotBlank() },
        expectedSessionIdHex = extras.text(SessionLaunchExtraKeys.SESSION_ID),
        airTemperatureC = extras.number(SessionLaunchExtraKeys.TEMPERATURE_C) ?: defaultAirTemperatureC,
        periodicRoundIntervalMilliseconds = extras.number(SessionLaunchExtraKeys.PERIODIC_MS)?.toInt(),
        scheduleLeadTimeMilliseconds = extras.number(SessionLaunchExtraKeys.LEAD_MS)?.toInt(),
        shadowRecording = extras.flag(SessionLaunchExtraKeys.SHADOW_WAV) ?: false,
        runId = extras.text(SessionLaunchExtraKeys.RUN_ID) ?: defaultRunId(role),
        transport = extras.text(SessionLaunchExtraKeys.TRANSPORT)?.let(SessionTransportKind::fromWireName) ?: SessionTransportKind.LOCAL_WIFI,
        relayUrl = extras.text(SessionLaunchExtraKeys.RELAY_URL)?.trim()?.takeIf { it.isNotEmpty() },
        typedJoinCode = extras.text(SessionLaunchExtraKeys.JOIN_CODE)?.trim()?.takeIf { it.isNotEmpty() },
        chirpOverrides = SessionChirpOverrides(
            scheduleMode = FieldScheduleModeWireNames.mode(extras.text(SessionLaunchExtraKeys.SCHEDULE)),
            slotDurationMilliseconds = extras.number(SessionLaunchExtraKeys.SLOT_MS)?.toLong(),
            waveformKind = ChirpLabWireNames.waveformKind(extras.text(SessionLaunchExtraKeys.WAVEFORM)),
            bandLowHz = extras.number(SessionLaunchExtraKeys.BAND_LOW_HZ),
            bandHighHz = extras.number(SessionLaunchExtraKeys.BAND_HIGH_HZ),
            chirpDurationSeconds = extras.number(SessionLaunchExtraKeys.DURATION_S),
            chirpPeakDbfs = extras.number(SessionLaunchExtraKeys.LEVEL_DBFS),
            outputChannel = outputChannelChoice(extras.text(SessionLaunchExtraKeys.CHANNEL)),
        ),
        displayName = extras.text(SessionLaunchExtraKeys.DISPLAY_NAME),
        captureSourceWireName = extras.text(SessionLaunchExtraKeys.SOURCE)?.takeIf { it.isNotBlank() },
        classifierChainJson = extras.text(SessionLaunchExtraKeys.CLASSIFIER_CHAIN_JSON)?.takeIf { it.isNotBlank() },
        enabledClassifierMembers = extras.text(SessionLaunchExtraKeys.MODELS)?.let(::parseModelsSelection),
        reportableSoundCategories = extras.text(SessionLaunchExtraKeys.SOUND_CATEGORIES)?.let(::parseSoundCategoriesSelection),
    )
}

/** `birds, drone` → [BIRDS, DRONE]; an unknown name fails the launch rather than being dropped. */
fun parseSoundCategoriesSelection(text: String): List<FieldReportableSoundCategory> =
    requireNotNull(FieldSoundCategoryWireNames.parse(text)) { "unknown sound category in sound_categories \"$text\"" }

/** `birdnet, yamnet` → [birdnet, yamnet]; blank → empty (every member off). */
fun parseModelsSelection(text: String): List<String> = text.split(',').map { it.trim() }.filter { it.isNotEmpty() }

private fun outputChannelChoice(name: String?): SessionChirpOutputChannelChoice? = when {
    name == null -> null
    name.equals(SessionLaunchExtraKeys.MODEL_DEFAULT_CHANNEL_NAME, ignoreCase = true) -> SessionChirpOutputChannelChoice.ModelDefault
    else -> ChirpLabWireNames.channel(name)?.let(SessionChirpOutputChannelChoice::Fixed)
}

/**
 * Inverse of [parseSessionLaunchParameters] for UI-started runs, so the
 * service has one input path. Values are String / Double / Int / Long /
 * Boolean; absent fields are omitted (so they parse back as absent).
 */
fun SessionLaunchParameters.toLaunchExtraMap(): Map<String, Any> = buildMap {
    put(SessionLaunchExtraKeys.SESSION_ROLE, role.wireName)
    hostAddress?.let { put(SessionLaunchExtraKeys.HOST_ADDRESS, it) }
    expectedSessionIdHex?.let { put(SessionLaunchExtraKeys.SESSION_ID, it) }
    put(SessionLaunchExtraKeys.TEMPERATURE_C, airTemperatureC)
    periodicRoundIntervalMilliseconds?.let { put(SessionLaunchExtraKeys.PERIODIC_MS, it) }
    scheduleLeadTimeMilliseconds?.let { put(SessionLaunchExtraKeys.LEAD_MS, it) }
    put(SessionLaunchExtraKeys.SHADOW_WAV, shadowRecording)
    put(SessionLaunchExtraKeys.RUN_ID, runId)
    put(SessionLaunchExtraKeys.TRANSPORT, transport.wireName)
    relayUrl?.let { put(SessionLaunchExtraKeys.RELAY_URL, it) }
    typedJoinCode?.let { put(SessionLaunchExtraKeys.JOIN_CODE, it) }
    chirpOverrides.scheduleMode?.let { put(SessionLaunchExtraKeys.SCHEDULE, FieldScheduleModeWireNames.name(it)) }
    chirpOverrides.slotDurationMilliseconds?.let { put(SessionLaunchExtraKeys.SLOT_MS, it) }
    chirpOverrides.waveformKind?.let { put(SessionLaunchExtraKeys.WAVEFORM, ChirpLabWireNames.waveformKindName(it)) }
    chirpOverrides.bandLowHz?.let { put(SessionLaunchExtraKeys.BAND_LOW_HZ, it) }
    chirpOverrides.bandHighHz?.let { put(SessionLaunchExtraKeys.BAND_HIGH_HZ, it) }
    chirpOverrides.chirpDurationSeconds?.let { put(SessionLaunchExtraKeys.DURATION_S, it) }
    chirpOverrides.chirpPeakDbfs?.let { put(SessionLaunchExtraKeys.LEVEL_DBFS, it) }
    when (val channel = chirpOverrides.outputChannel) {
        null -> Unit
        SessionChirpOutputChannelChoice.ModelDefault -> put(SessionLaunchExtraKeys.CHANNEL, SessionLaunchExtraKeys.MODEL_DEFAULT_CHANNEL_NAME)
        is SessionChirpOutputChannelChoice.Fixed -> put(SessionLaunchExtraKeys.CHANNEL, ChirpLabWireNames.channelName(channel.channel))
    }
    displayName?.let { put(SessionLaunchExtraKeys.DISPLAY_NAME, it) }
    captureSourceWireName?.let { put(SessionLaunchExtraKeys.SOURCE, it) }
    classifierChainJson?.let { put(SessionLaunchExtraKeys.CLASSIFIER_CHAIN_JSON, it) }
    enabledClassifierMembers?.let { put(SessionLaunchExtraKeys.MODELS, it.joinToString(",")) }
    reportableSoundCategories?.let { put(SessionLaunchExtraKeys.SOUND_CATEGORIES, FieldSoundCategoryWireNames.joined(it)) }
}
