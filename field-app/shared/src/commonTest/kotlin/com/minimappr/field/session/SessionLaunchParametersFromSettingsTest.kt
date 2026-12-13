package com.minimappr.field.session

import com.minimappr.field.ffi.FieldChirpScheduleMode
import com.minimappr.field.ffi.FieldStereoChannel
import com.minimappr.field.session.entry.SessionTransportKind
import com.minimappr.field.settings.FieldUserSettings
import com.minimappr.field.settings.FieldUserSettingsDefaults
import com.minimappr.field.settings.RustFieldClassifierChainDefaults
import com.minimappr.field.settings.toFieldMeshTuning
import kotlin.test.Test
import kotlin.test.assertEquals

/** UI path: saved settings → launch parameters → (extras) → the tuning and device values the FFI gets. */
class SessionLaunchParametersFromSettingsTest {
    private val defaults = FieldUserSettingsDefaults.create(RustFieldClassifierChainDefaults, defaultPhoneName = "Pixel 7a")

    private val edited: FieldUserSettings = defaults.copy(
        session = defaults.session.copy(
            scheduleMode = FieldChirpScheduleMode.SILENT_UNTIL_NEEDED,
            periodicRoundIntervalMs = 15_000,
            airTemperatureC = 4.0,
            waveform = defaults.session.waveform.copy(bandLowHz = 11_000.0, bandHighHz = 17_000.0),
        ),
        device = defaults.device.copy(
            phoneName = "Bench 3a",
            chirpPeakDbfs = -9.0,
            chirpOutputChannel = FieldStereoChannel.LEFT,
            captureSourceWireName = "voice_recognition",
            relayUrl = "http://192.168.1.30:8787",
        ),
    )

    private fun parseBack(parameters: SessionLaunchParameters) =
        parseSessionLaunchParameters(LaunchExtraValues(parameters.toLaunchExtraMap()::get), SessionLaunchRole.HOST, 20.0) { "unused" }

    @Test
    fun hostTuningEqualsTheSavedSettingsTuningAfterTheExtrasHop() {
        val parameters = sessionLaunchParametersFromSettings(edited, SessionLaunchRole.HOST, "run-1", SessionTransportKind.CLOUD_RELAY)
        assertEquals(edited.toFieldMeshTuning(), parameters.meshTuning())
        assertEquals(edited.toFieldMeshTuning(), parseBack(parameters).meshTuning())
        assertEquals(parameters, parseBack(parameters))
    }

    @Test
    fun defaultSettingsReproduceTheFfiDefaultsIncludingTheModelDefaultChannel() {
        val parameters = sessionLaunchParametersFromSettings(defaults, SessionLaunchRole.HOST, "run-1")
        assertEquals(defaults.toFieldMeshTuning(), parseBack(parameters).meshTuning())
        assertEquals(SessionChirpOutputChannelChoice.ModelDefault, parameters.chirpOverrides.outputChannel)
    }

    @Test
    fun deviceValuesAndTheChainTravelWithTheLaunch() {
        val parameters = sessionLaunchParametersFromSettings(
            edited, SessionLaunchRole.JOIN, "run-2", SessionTransportKind.CLOUD_RELAY, typedJoinCode = "ABCD-123456",
        )
        assertEquals("Bench 3a", parameters.displayName)
        assertEquals("voice_recognition", parameters.captureSourceWireName)
        assertEquals("http://192.168.1.30:8787", parameters.relayUrl)
        assertEquals("ABCD-123456", parameters.typedJoinCode)
        assertEquals(edited.session.classifierChainJson, parameters.classifierChainJson)
        assertEquals(edited.session.reportableSoundCategories, parameters.reportableSoundCategories)
        // The running members follow the categories; the saved chain contributes its thresholds.
        assertEquals(chainJsonForSoundCategories(edited.session.classifierChainJson, edited.session.reportableSoundCategories), parameters.effectiveClassifierChainJson())
    }

    @Test
    fun soloStaysSilentWhateverTheSchedule() {
        val periodic = edited.copy(session = edited.session.copy(scheduleMode = FieldChirpScheduleMode.PERIODIC))
        val solo = sessionLaunchParametersFromSettings(periodic, SessionLaunchRole.SOLO_CAPTURE, "capture-1")
        assertEquals(FieldChirpScheduleMode.SILENT_UNTIL_NEEDED, solo.meshTuning().scheduleMode)
        assertEquals(null, solo.effectiveTransport)
    }
}
