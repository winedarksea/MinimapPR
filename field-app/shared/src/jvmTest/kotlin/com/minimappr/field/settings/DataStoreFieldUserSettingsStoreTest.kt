package com.minimappr.field.settings

import com.minimappr.field.ffi.setChainMemberEnabled
import com.minimappr.field.ffi.FieldChirpScheduleMode
import com.minimappr.field.ffi.FieldChirpWaveformKind
import com.minimappr.field.ffi.FieldStereoChannel
import com.minimappr.field.ffi.defaultFieldMeshTuning
import com.minimappr.field.location.FieldStoredLocationFix
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertTrue

class DataStoreFieldUserSettingsStoreTest {
    @Test
    fun freshStoreHoldsTodaysCompileTimeDefaults() = runBlocking {
        val opened = OpenFieldUserSettingsStore.open(temporaryFieldUserSettingsFile())
        val settings = opened.store.settings.value
        // Literal values pin "defaults equal today's launch behaviour" (default_field_mesh_tuning, 2026-11-28).
        assertEquals(FieldChirpScheduleMode.PERIODIC, settings.session.scheduleMode)
        assertEquals(10_000L, settings.session.periodicRoundIntervalMs)
        assertEquals(1_000L, settings.session.scheduleLeadTimeMs)
        assertEquals(defaultFieldMeshTuning().slotDurationMs.toLong(), settings.session.slotDurationMs)
        assertEquals(FieldChirpWaveformKind.UP_DOWN_HYPERBOLIC, settings.session.waveform.kind)
        assertEquals(12_000.0, settings.session.waveform.bandLowHz)
        assertEquals(18_000.0, settings.session.waveform.bandHighHz)
        assertEquals(20.0, settings.session.airTemperatureC)
        assertEquals(FakeFieldClassifierChainDefaults().defaultClassifierChainJson(), settings.session.classifierChainJson)
        assertEquals(TEST_DEFAULT_PHONE_NAME, settings.device.phoneName)
        assertEquals(-3.0, settings.device.chirpPeakDbfs)
        assertEquals(null, settings.device.chirpOutputChannel)
        assertEquals(null, settings.device.captureSourceWireName)
        assertEquals(false, settings.device.allowModelDownloadOnMeteredNetwork)
        assertEquals(null, settings.device.relayUrl)
        assertEquals(true, settings.device.flagRegionallyUnusualSpecies)
        assertEquals(null, settings.device.lastKnownLocation)
        assertEquals(defaultFieldMeshTuning(), settings.toFieldMeshTuning())
        assertTrue(opened.rawPreferences().isEmpty(), "defaults are not written to disk")
        opened.close()
    }

    @Test
    fun savedSettingsSurviveReopeningTheFile() = runBlocking {
        val settingsFile = temporaryFieldUserSettingsFile()
        val first = OpenFieldUserSettingsStore.open(settingsFile)
        val result = first.store.update { current ->
            current.copy(
                session = current.session.copy(
                    scheduleMode = FieldChirpScheduleMode.SILENT_UNTIL_NEEDED,
                    periodicRoundIntervalMs = 15_000,
                    waveform = current.session.waveform.copy(kind = FieldChirpWaveformKind.LINEAR_FM, bandLowHz = 11_000.0),
                    airTemperatureC = 4.5,
                    classifierChainJson = setChainMemberEnabled(current.session.classifierChainJson, "yamnet", true),
                ),
                device = current.device.copy(
                    phoneName = "Kitchen",
                    chirpPeakDbfs = -9.0,
                    chirpOutputChannel = FieldStereoChannel.RIGHT,
                    captureSourceWireName = "unprocessed",
                    allowModelDownloadOnMeteredNetwork = true,
                    relayUrl = "wss://relay.example/field",
                    flagRegionallyUnusualSpecies = false,
                    lastKnownLocation = FieldStoredLocationFix(44.987, -93.258, 1_500f, 1_764_950_400_000L, isApproximate = true),
                ),
            )
        }
        val applied = assertIs<FieldSettingsUpdateResult.Applied>(result).newSettings
        assertEquals(applied, first.store.settings.first { it == applied })
        first.close()

        val reopened = OpenFieldUserSettingsStore.open(settingsFile)
        assertEquals(applied, reopened.store.settings.value)
        reopened.close()
    }

    @Test
    fun sessionAndDeviceScopesAreStoredAndEditedIndependently() = runBlocking {
        val opened = OpenFieldUserSettingsStore.open(temporaryFieldUserSettingsFile())
        val defaults = opened.store.settings.value
        opened.store.updateSessionPreferences { it.copy(periodicRoundIntervalMs = 20_000) }
        val afterSessionEdit = opened.store.settings.first { it.session.periodicRoundIntervalMs == 20_000L }
        assertEquals(defaults.device, afterSessionEdit.device)
        assertTrue(opened.rawPreferences().keys.all { it.name.startsWith("session_") })

        opened.store.updateDevicePreferences { it.copy(phoneName = "Porch") }
        val afterDeviceEdit = opened.store.settings.first { it.device.phoneName == "Porch" }
        assertEquals(afterSessionEdit.session, afterDeviceEdit.session)
        assertEquals(setOf("session_periodic_round_interval_ms", "device_phone_name"), opened.rawPreferences().keys.map { it.name }.toSet())
        opened.close()
    }

    @Test
    fun clearingTheLastKnownLocationRemovesAllItsKeys() = runBlocking {
        val opened = OpenFieldUserSettingsStore.open(temporaryFieldUserSettingsFile())
        val fix = FieldStoredLocationFix(44.987, -93.258, 4.5f, 1_764_950_400_000L, isApproximate = false)
        opened.store.updateDevicePreferences { it.copy(lastKnownLocation = fix) }
        assertEquals(fix, opened.store.settings.first { it.device.lastKnownLocation != null }.device.lastKnownLocation)
        assertEquals(5, opened.rawPreferences().size)
        opened.store.updateDevicePreferences { it.copy(lastKnownLocation = null) }
        assertTrue(opened.rawPreferences().isEmpty())
        opened.close()
    }

    @Test
    fun settingAValueBackToItsDefaultRemovesItFromDisk() = runBlocking {
        val opened = OpenFieldUserSettingsStore.open(temporaryFieldUserSettingsFile())
        val defaults = opened.store.settings.value
        opened.store.updateSessionPreferences { it.copy(scheduleLeadTimeMs = 1_500) }
        assertEquals(1, opened.rawPreferences().size)
        opened.store.updateSessionPreferences { it.copy(scheduleLeadTimeMs = defaults.session.scheduleLeadTimeMs) }
        assertTrue(opened.rawPreferences().isEmpty())
        opened.close()
    }

    @Test
    fun rejectedUpdateKeepsThePreviousValuesInMemoryAndOnDisk() = runBlocking {
        val settingsFile = temporaryFieldUserSettingsFile()
        val opened = OpenFieldUserSettingsStore.open(settingsFile)
        opened.store.updateDevicePreferences { it.copy(phoneName = "Barn") }
        val beforeRejectedEdit = opened.store.settings.first { it.device.phoneName == "Barn" }

        val result = opened.store.update { current ->
            current.copy(
                session = current.session.copy(periodicRoundIntervalMs = 500, airTemperatureC = 90.0),
                device = current.device.copy(phoneName = "Shed", chirpPeakDbfs = 3.0),
            )
        }
        val violations = assertIs<FieldSettingsUpdateResult.Rejected>(result).violations
        assertEquals(
            setOf(FieldSettingField.PERIODIC_ROUND_INTERVAL_MS, FieldSettingField.AIR_TEMPERATURE_C, FieldSettingField.CHIRP_PEAK_DBFS),
            violations.map { it.field }.toSet(),
        )
        assertEquals(beforeRejectedEdit, opened.store.settings.value)
        opened.close()

        val reopened = OpenFieldUserSettingsStore.open(settingsFile)
        assertEquals(beforeRejectedEdit, reopened.store.settings.value)
        reopened.close()
    }

    @Test
    fun concurrentUpdatesToDifferentFieldsBothLand() = runBlocking {
        val opened = OpenFieldUserSettingsStore.open(temporaryFieldUserSettingsFile())
        listOf(
            async { opened.store.updateSessionPreferences { it.copy(airTemperatureC = 5.0) } },
            async { opened.store.updateDevicePreferences { it.copy(phoneName = "Gate") } },
        ).awaitAll()
        val settings = opened.store.settings.first { it.device.phoneName == "Gate" && it.session.airTemperatureC == 5.0 }
        assertEquals(5.0, settings.session.airTemperatureC)
        opened.close()
    }
}
