package com.minimappr.field.session

import com.minimappr.field.session.entry.SessionTransportKind
import com.minimappr.field.settings.FieldUserSettings
import com.minimappr.field.settings.toFieldMeshTuning

/**
 * The UI path: every user-settable value comes from the saved settings, so
 * the run's mesh tuning equals `settings.toFieldMeshTuning()` (solo still
 * forces silent-until-needed). Scripted launches never come through here.
 */
@Suppress("LongParameterList")
fun sessionLaunchParametersFromSettings(
    settings: FieldUserSettings,
    role: SessionLaunchRole,
    runId: String,
    transport: SessionTransportKind = SessionTransportKind.LOCAL_WIFI,
    hostAddress: String? = null,
    expectedSessionIdHex: String? = null,
    typedJoinCode: String? = null,
): SessionLaunchParameters {
    val tuning = settings.toFieldMeshTuning()
    return SessionLaunchParameters(
        role = role,
        hostAddress = hostAddress,
        expectedSessionIdHex = expectedSessionIdHex,
        airTemperatureC = tuning.airTemperatureC,
        periodicRoundIntervalMilliseconds = tuning.periodicRoundIntervalMs.toInt(),
        scheduleLeadTimeMilliseconds = tuning.scheduleLeadTimeMs.toInt(),
        runId = runId,
        transport = transport,
        relayUrl = settings.device.relayUrl,
        typedJoinCode = typedJoinCode,
        chirpOverrides = SessionChirpOverrides(
            scheduleMode = tuning.scheduleMode,
            slotDurationMilliseconds = tuning.slotDurationMs.toLong(),
            waveformKind = tuning.waveform.kind,
            bandLowHz = tuning.waveform.bandLowHz,
            bandHighHz = tuning.waveform.bandHighHz,
            chirpDurationSeconds = tuning.waveform.durationS,
            chirpPeakDbfs = tuning.chirpPeakDbfs,
            outputChannel = tuning.chirpOutputChannel?.let(SessionChirpOutputChannelChoice::Fixed)
                ?: SessionChirpOutputChannelChoice.ModelDefault,
        ),
        displayName = settings.device.phoneName,
        captureSourceWireName = settings.device.captureSourceWireName,
        classifierChainJson = settings.session.classifierChainJson,
        reportableSoundCategories = settings.session.reportableSoundCategories,
    )
}
