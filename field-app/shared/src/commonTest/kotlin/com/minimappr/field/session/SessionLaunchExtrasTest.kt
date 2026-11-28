package com.minimappr.field.session

import com.minimappr.field.ffi.FieldChirpScheduleMode
import com.minimappr.field.ffi.FieldChirpWaveformKind
import com.minimappr.field.ffi.FieldStereoChannel
import com.minimappr.field.ffi.defaultFieldMeshTuning
import com.minimappr.field.session.entry.SessionTransportKind
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

/** The `mode session` extras contract: historic keys unchanged, new keys additive, absent = old behaviour. */
class SessionLaunchExtrasTest {
    private val defaultAirTemperatureC = 20.0

    private fun parse(extras: Map<String, Any?>, defaultRole: SessionLaunchRole = SessionLaunchRole.HOST) =
        parseSessionLaunchParameters(LaunchExtraValues(extras::get), defaultRole, defaultAirTemperatureC) { role -> "run-${role.wireName}" }

    @Test
    fun noExtrasIsTheHistoricLanHostOnFfiDefaults() {
        val parameters = parse(emptyMap())
        assertEquals(SessionLaunchRole.HOST, parameters.role)
        assertEquals(SessionTransportKind.LOCAL_WIFI, parameters.transport)
        assertEquals("run-host", parameters.runId)
        assertNull(parameters.relayUrl)
        assertNull(parameters.typedJoinCode)
        assertNull(parameters.enabledClassifierMembers)
        assertNull(parameters.classifierChainJson)
        assertNull(parameters.displayName)
        assertEquals(defaultFieldMeshTuning().copy(airTemperatureC = defaultAirTemperatureC), parameters.meshTuning())
    }

    @Test
    fun historicKeysKeepTheirMeaningWhateverTheAdbExtraKind() {
        val parameters = parse(
            mapOf(
                SessionLaunchExtraKeys.SESSION_ROLE to "join",
                SessionLaunchExtraKeys.HOST_ADDRESS to "192.168.1.30:47480",
                SessionLaunchExtraKeys.SESSION_ID to "00112233445566778899aabbccddeeff",
                SessionLaunchExtraKeys.TEMPERATURE_C to 5.5f,
                SessionLaunchExtraKeys.PERIODIC_MS to "7000",
                SessionLaunchExtraKeys.LEAD_MS to 800,
                SessionLaunchExtraKeys.SHADOW_WAV to "true",
                SessionLaunchExtraKeys.RUN_ID to "bench-1",
            ),
        )
        assertEquals(SessionLaunchRole.JOIN, parameters.role)
        assertEquals("192.168.1.30:47480", parameters.hostAddress)
        assertEquals("00112233445566778899aabbccddeeff", parameters.expectedSessionIdHex)
        assertEquals(5.5, parameters.airTemperatureC)
        assertEquals(7_000uL, parameters.meshTuning().periodicRoundIntervalMs)
        assertEquals(800uL, parameters.meshTuning().scheduleLeadTimeMs)
        assertEquals(true, parameters.shadowRecording)
        assertEquals("bench-1", parameters.runId)
    }

    @Test
    fun relayExtrasAndModelsSelectionParse() {
        val parameters = parse(
            mapOf(
                SessionLaunchExtraKeys.SESSION_ROLE to "join",
                SessionLaunchExtraKeys.TRANSPORT to "relay",
                SessionLaunchExtraKeys.RELAY_URL to " http://192.168.1.30:8787 ",
                SessionLaunchExtraKeys.JOIN_CODE to "K7QX-731904",
                SessionLaunchExtraKeys.MODELS to "birdnet, 4 ,,drone_head",
            ),
        )
        assertEquals(SessionTransportKind.CLOUD_RELAY, parameters.transport)
        assertEquals(SessionTransportKind.CLOUD_RELAY, parameters.effectiveTransport)
        assertEquals("http://192.168.1.30:8787", parameters.relayUrl)
        assertEquals("K7QX-731904", parameters.typedJoinCode)
        assertEquals(listOf("birdnet", "4", "drone_head"), parameters.enabledClassifierMembers)
        assertEquals(emptyList(), parse(mapOf(SessionLaunchExtraKeys.MODELS to "")).enabledClassifierMembers, "blank = every member off")
    }

    @Test
    fun unknownNamesReadAsAbsentAndSoloHasNoTransport() {
        val parameters = parse(
            mapOf(
                SessionLaunchExtraKeys.TRANSPORT to "carrier-pigeon",
                SessionLaunchExtraKeys.SCHEDULE to "sometimes",
                SessionLaunchExtraKeys.CHANNEL to "middle",
            ),
        )
        assertEquals(SessionTransportKind.LOCAL_WIFI, parameters.transport)
        assertNull(parameters.chirpOverrides.scheduleMode)
        assertNull(parameters.chirpOverrides.outputChannel)
        val solo = parse(mapOf(SessionLaunchExtraKeys.TRANSPORT to "relay"), SessionLaunchRole.SOLO_CAPTURE)
        assertNull(solo.effectiveTransport)
        assertEquals(FieldChirpScheduleMode.SILENT_UNTIL_NEEDED, solo.meshTuning().scheduleMode)
    }

    @Test
    fun everyFieldSurvivesTheExtrasRoundTrip() {
        val original = SessionLaunchParameters(
            role = SessionLaunchRole.JOIN,
            hostAddress = "10.0.0.2:47480",
            expectedSessionIdHex = "00112233445566778899aabbccddeeff",
            airTemperatureC = 12.5,
            periodicRoundIntervalMilliseconds = 9_000,
            scheduleLeadTimeMilliseconds = 1_200,
            shadowRecording = true,
            runId = "session-join-1",
            transport = SessionTransportKind.CLOUD_RELAY,
            relayUrl = "https://relay.example.org",
            typedJoinCode = "ABCD-123456",
            chirpOverrides = SessionChirpOverrides(
                scheduleMode = FieldChirpScheduleMode.SILENT_UNTIL_NEEDED,
                slotDurationMilliseconds = 120,
                waveformKind = FieldChirpWaveformKind.LINEAR_FM,
                bandLowHz = 11_000.0,
                bandHighHz = 17_000.0,
                chirpDurationSeconds = 0.04,
                chirpPeakDbfs = -9.0,
                outputChannel = SessionChirpOutputChannelChoice.Fixed(FieldStereoChannel.RIGHT),
            ),
            displayName = "Bench 7a",
            captureSourceWireName = "unprocessed",
            classifierChainJson = """{"schema_version":1}""",
            enabledClassifierMembers = listOf("birdnet", "yamnet"),
        )
        assertEquals(original, parse(original.toLaunchExtraMap()))
        val modelDefaultChannel = original.copy(chirpOverrides = SessionChirpOverrides(outputChannel = SessionChirpOutputChannelChoice.ModelDefault))
        assertEquals(modelDefaultChannel, parse(modelDefaultChannel.toLaunchExtraMap()))
        assertNull(modelDefaultChannel.meshTuning().chirpOutputChannel, "model_default = the per-model speaker table")
    }
}
