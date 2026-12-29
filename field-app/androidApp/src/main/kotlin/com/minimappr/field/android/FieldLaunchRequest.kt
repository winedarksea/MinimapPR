package com.minimappr.field.android

import android.os.Bundle
import com.minimappr.field.FieldAppConfiguration
import com.minimappr.field.chirplab.ChirpLabCaptureSource
import com.minimappr.field.chirplab.ChirpLabRole
import com.minimappr.field.chirplab.ChirpLabRunParameters
import com.minimappr.field.chirplab.ChirpLabSharedSchedule
import com.minimappr.field.chirplab.ChirpLabWireNames
import com.minimappr.field.ffi.FieldChirpWaveformSpec
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.session.LaunchExtraValues
import com.minimappr.field.session.SessionLaunchExtraKeys
import com.minimappr.field.session.SessionLaunchParameters
import com.minimappr.field.session.SessionLaunchRole
import com.minimappr.field.session.number
import com.minimappr.field.session.parseSessionLaunchParameters
import com.minimappr.field.session.toLaunchExtraMap
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Keys that carry a start to the service and through saved state, and the
 * contract the laptop scripts use with `adb shell am start ... --es mode
 * chirp_lab|session ...` on the debug build's `ScriptLaunchActivity`.
 * Missing extras take defaults; without `mode` there is no start. Session and
 * capture (solo) modes read the keys in [SessionLaunchExtraKeys] (shared, so
 * the parser is JVM-tested); the session constants here alias them.
 */
object FieldLaunchExtras {
    const val MODE = "mode"
    const val ROLE = "role"
    const val RUN_ID = "run_id"
    const val PERIOD_MS = "period_ms"
    const val WAVEFORM = "waveform"
    const val BAND_LOW_HZ = "band_low_hz"
    const val BAND_HIGH_HZ = "band_high_hz"
    const val DURATION_S = "duration_s"
    const val CHANNEL = "channel"
    /** Comma-separated per-emission rotation, e.g. `left,right,both`. */
    const val CHANNEL_CYCLE = "channel_cycle"
    const val SOURCE = "source"
    const val LEVEL_DBFS = "level_dbfs"
    const val LEAD_MS = "lead_ms"
    /** A field session's shared-clock slot ([ChirpLabSharedSchedule]): all four or none. */
    const val ANCHOR_WALL_MS = "anchor_wall_ms"
    const val SLOT_OFFSET_MS = "slot_offset_ms"
    const val EMISSION_COUNT = "emission_count"
    const val STOP_AT_WALL_MS = "stop_at_wall_ms"
    const val SESSION_ROLE = SessionLaunchExtraKeys.SESSION_ROLE
    const val HOST_ADDRESS = SessionLaunchExtraKeys.HOST_ADDRESS
    const val SESSION_ID = SessionLaunchExtraKeys.SESSION_ID
    const val TEMPERATURE_C = SessionLaunchExtraKeys.TEMPERATURE_C
    const val PERIODIC_MS = SessionLaunchExtraKeys.PERIODIC_MS
    const val SHADOW_WAV = SessionLaunchExtraKeys.SHADOW_WAV
    const val TRANSPORT = SessionLaunchExtraKeys.TRANSPORT
    const val RELAY_URL = SessionLaunchExtraKeys.RELAY_URL
    const val JOIN_CODE = SessionLaunchExtraKeys.JOIN_CODE
    const val MODELS = SessionLaunchExtraKeys.MODELS
}

sealed interface FieldLaunchRequest {
    val mode: FieldServiceMode

    /** Solo listening: a one-phone host ([SessionLaunchRole.SOLO_CAPTURE]). */
    data class Capture(val parameters: SessionLaunchParameters) : FieldLaunchRequest {
        override val mode = FieldServiceMode.CAPTURE
    }

    data class ChirpLab(val parameters: ChirpLabRunParameters) : FieldLaunchRequest {
        override val mode = FieldServiceMode.CHIRP_LAB
    }

    data class Session(val parameters: SessionLaunchParameters) : FieldLaunchRequest {
        override val mode = FieldServiceMode.SESSION
    }
}

private const val RUN_ID_TIMESTAMP_PATTERN = "yyyyMMdd-HHmmss"

fun defaultRunId(prefix: String): String =
    "$prefix-${SimpleDateFormat(RUN_ID_TIMESTAMP_PATTERN, Locale.US).format(Date())}"

/** Raw values whatever kind adb sent them as (--ei/--el/--ef/--ed/--es/--ez). */
@Suppress("DEPRECATION") // typed getters would reject the other adb extra kinds
private fun Bundle.launchExtraValues() = LaunchExtraValues { key -> get(key) }

private fun Bundle.number(key: String): Double? = launchExtraValues().number(key)

/** Null when the bundle has no (known) mode: show the normal UI only. */
fun parseFieldLaunchRequest(extras: Bundle?, configuration: FieldAppConfiguration): FieldLaunchRequest? {
    if (extras == null) return null
    return when (FieldServiceMode.fromWireName(extras.getString(FieldLaunchExtras.MODE))) {
        FieldServiceMode.CAPTURE -> FieldLaunchRequest.Capture(parseSolo(extras, configuration))
        FieldServiceMode.CHIRP_LAB -> FieldLaunchRequest.ChirpLab(parseChirpLab(extras, configuration))
        FieldServiceMode.SESSION -> FieldLaunchRequest.Session(parseSession(extras, configuration))
        null -> null
    }
}

private fun parseChirpLab(extras: Bundle, configuration: FieldAppConfiguration): ChirpLabRunParameters {
    val role = ChirpLabRole.fromWireName(extras.getString(FieldLaunchExtras.ROLE)) ?: ChirpLabRole.A
    val defaults = ChirpLabRunParameters.defaults(configuration.chirpLab, defaultRunId("chirp-${role.wireName}"), role)
    return defaults.copy(
        runId = extras.getString(FieldLaunchExtras.RUN_ID) ?: defaults.runId,
        periodMilliseconds = extras.number(FieldLaunchExtras.PERIOD_MS)?.toInt() ?: defaults.periodMilliseconds,
        leadMilliseconds = extras.number(FieldLaunchExtras.LEAD_MS)?.toInt() ?: defaults.leadMilliseconds,
        waveform = FieldChirpWaveformSpec(
            kind = ChirpLabWireNames.waveformKind(extras.getString(FieldLaunchExtras.WAVEFORM)) ?: defaults.waveform.kind,
            bandLowHz = extras.number(FieldLaunchExtras.BAND_LOW_HZ) ?: defaults.waveform.bandLowHz,
            bandHighHz = extras.number(FieldLaunchExtras.BAND_HIGH_HZ) ?: defaults.waveform.bandHighHz,
            durationS = extras.number(FieldLaunchExtras.DURATION_S) ?: defaults.waveform.durationS,
        ),
        channel = ChirpLabWireNames.channel(extras.getString(FieldLaunchExtras.CHANNEL)) ?: defaults.channel,
        captureSource = ChirpLabCaptureSource.fromWireName(extras.getString(FieldLaunchExtras.SOURCE)) ?: defaults.captureSource,
        levelDbfs = extras.number(FieldLaunchExtras.LEVEL_DBFS) ?: defaults.levelDbfs,
        channelCycle = ChirpLabWireNames.channelCycle(extras.getString(FieldLaunchExtras.CHANNEL_CYCLE)) ?: defaults.channelCycle,
        sharedSchedule = ChirpLabSharedSchedule.fromLaunchValues(
            anchorWallMs = extras.number(FieldLaunchExtras.ANCHOR_WALL_MS)?.toLong(),
            slotOffsetMs = extras.number(FieldLaunchExtras.SLOT_OFFSET_MS)?.toInt(),
            emissionCount = extras.number(FieldLaunchExtras.EMISSION_COUNT)?.toInt(),
            stopAtWallMs = extras.number(FieldLaunchExtras.STOP_AT_WALL_MS)?.toLong(),
        ),
    )
}

private fun parseSession(extras: Bundle, configuration: FieldAppConfiguration): SessionLaunchParameters =
    parseSessionLaunchParameters(
        extras.launchExtraValues(), SessionLaunchRole.HOST, configuration.session.defaultAirTemperatureC,
    ) { role -> defaultRunId("session-${role.wireName}") }

/** Capture mode is always solo, whatever `session_role` says; the other session keys apply. */
private fun parseSolo(extras: Bundle, configuration: FieldAppConfiguration): SessionLaunchParameters =
    parseSessionLaunchParameters(
        extras.launchExtraValues(), SessionLaunchRole.SOLO_CAPTURE, configuration.session.defaultAirTemperatureC,
    ) { defaultRunId("capture") }.copy(role = SessionLaunchRole.SOLO_CAPTURE)

/** Capture defaults for a UI start with no settings applied (debug panel). */
fun defaultSoloLaunchParameters(configuration: FieldAppConfiguration): SessionLaunchParameters = SessionLaunchParameters(
    role = SessionLaunchRole.SOLO_CAPTURE,
    airTemperatureC = configuration.session.defaultAirTemperatureC,
    runId = defaultRunId("capture"),
)

/** Inverse of the parser for UI-started runs, so the service has one input path. */
fun FieldLaunchRequest.toExtras(): Bundle = Bundle().apply {
    putString(FieldLaunchExtras.MODE, mode.wireName)
    when (val request = this@toExtras) {
        is FieldLaunchRequest.Capture -> putSessionExtras(request.parameters)
        is FieldLaunchRequest.ChirpLab -> request.parameters.let { parameters ->
            putString(FieldLaunchExtras.ROLE, parameters.role.wireName)
            putString(FieldLaunchExtras.RUN_ID, parameters.runId)
            putInt(FieldLaunchExtras.PERIOD_MS, parameters.periodMilliseconds)
            putInt(FieldLaunchExtras.LEAD_MS, parameters.leadMilliseconds)
            putString(FieldLaunchExtras.WAVEFORM, ChirpLabWireNames.waveformKindName(parameters.waveform.kind))
            putDouble(FieldLaunchExtras.BAND_LOW_HZ, parameters.waveform.bandLowHz)
            putDouble(FieldLaunchExtras.BAND_HIGH_HZ, parameters.waveform.bandHighHz)
            putDouble(FieldLaunchExtras.DURATION_S, parameters.waveform.durationS)
            putString(FieldLaunchExtras.CHANNEL, ChirpLabWireNames.channelName(parameters.channel))
            putString(FieldLaunchExtras.SOURCE, parameters.captureSource.wireName)
            putDouble(FieldLaunchExtras.LEVEL_DBFS, parameters.levelDbfs)
            if (parameters.channelCycle.isNotEmpty()) {
                putString(FieldLaunchExtras.CHANNEL_CYCLE, ChirpLabWireNames.channelCycleName(parameters.channelCycle))
            }
            parameters.sharedSchedule?.let {
                putLong(FieldLaunchExtras.ANCHOR_WALL_MS, it.anchorWallMilliseconds)
                putInt(FieldLaunchExtras.SLOT_OFFSET_MS, it.slotOffsetMilliseconds)
                putInt(FieldLaunchExtras.EMISSION_COUNT, it.emissionCount)
                putLong(FieldLaunchExtras.STOP_AT_WALL_MS, it.stopAtWallMilliseconds)
            }
        }
        is FieldLaunchRequest.Session -> putSessionExtras(request.parameters)
    }
}

private fun Bundle.putSessionExtras(parameters: SessionLaunchParameters) {
    parameters.toLaunchExtraMap().forEach { (key, value) ->
        when (value) {
            is String -> putString(key, value)
            is Double -> putDouble(key, value)
            is Int -> putInt(key, value)
            is Long -> putLong(key, value)
            is Boolean -> putBoolean(key, value)
            else -> error("launch extra $key has unsupported type ${value::class}")
        }
    }
}
