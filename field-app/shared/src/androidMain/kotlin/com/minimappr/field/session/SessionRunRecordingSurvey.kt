package com.minimappr.field.session

import android.content.Context
import com.minimappr.field.audio.AndroidDuplexAudioRig
import com.minimappr.field.chirplab.AndroidDeviceSurvey
import com.minimappr.field.chirplab.ChirpLabWireNames
import com.minimappr.field.ffi.FieldMeshTuning
import com.minimappr.field.recording.FieldRunRecording

/** `session.json` label for "the per-model speaker table picks the channel". */
internal const val MODEL_DEFAULT_CHANNEL_LABEL = "model_default"

/** Writes the shadow recording's `session.json` (schedule, waveform, audio paths) once audio is up. */
internal fun FieldRunRecording.writeSessionSurvey(
    context: Context,
    parameters: SessionLaunchParameters,
    tuning: FieldMeshTuning,
    identity: FieldSessionIdentity,
    duplexRig: AndroidDuplexAudioRig,
) {
    writeSessionJson(
        AndroidDeviceSurvey(context).sessionJson(
            runId = parameters.runId,
            role = parameters.role.wireName,
            mode = "session",
            schedule = {
                put("period_ms", tuning.periodicRoundIntervalMs.toLong())
                put("lead_ms", tuning.scheduleLeadTimeMs.toLong())
                put("slot_ms", tuning.slotDurationMs.toLong())
                putObject("waveform") {
                    put("kind", ChirpLabWireNames.waveformKindName(tuning.waveform.kind))
                    put("band_low_hz", tuning.waveform.bandLowHz)
                    put("band_high_hz", tuning.waveform.bandHighHz)
                    put("duration_s", tuning.waveform.durationS)
                }
                put("channel", tuning.chirpOutputChannel?.let(ChirpLabWireNames::channelName) ?: MODEL_DEFAULT_CHANNEL_LABEL)
                put("level_dbfs", tuning.chirpPeakDbfs)
                put("air_temperature_c", tuning.airTemperatureC)
                put("node_id", identity.nodeId.toLong())
                put("transport", parameters.effectiveTransport?.wireName)
            },
            paths = duplexRig.audioPathFacts(parameters.captureSourceWireName ?: "default"),
            activeMicrophones = duplexRig.activeMicrophones(),
            startedNanoTime = duplexRig.startedNanoTime,
            startedWallClockMilliseconds = duplexRig.startedWallClockMilliseconds,
        )
    )
}
