package com.minimappr.field.settings

import com.minimappr.field.FieldIdentityConfiguration
import com.minimappr.field.ffi.FieldChirpScheduleMode
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class RustBackedFieldSettingsValidatorTest {
    private val identityConfiguration = FieldIdentityConfiguration()
    private val validator = RustBackedFieldSettingsValidator(identityConfiguration)
    private val defaults = testFieldUserSettingsDefaults()

    private fun violatedFields(settings: FieldUserSettings) = validator.validate(settings).map { it.field }.toSet()

    @Test
    fun defaultsAreValid() {
        assertTrue(validator.validate(defaults).isEmpty())
    }

    @Test
    fun shortPeriodicIntervalIsRejectedOnlyInPeriodicMode() {
        val shortInterval = defaults.copy(session = defaults.session.copy(periodicRoundIntervalMs = 1_999))
        assertEquals(setOf(FieldSettingField.PERIODIC_ROUND_INTERVAL_MS), violatedFields(shortInterval))
        val silent = shortInterval.copy(session = shortInterval.session.copy(scheduleMode = FieldChirpScheduleMode.SILENT_UNTIL_NEEDED))
        assertTrue(violatedFields(silent).isEmpty())
    }

    @Test
    fun slotMustLeaveFlightTimeAfterTheChirp() {
        assertEquals(setOf(FieldSettingField.SLOT_DURATION_MS), violatedFields(defaults.copy(session = defaults.session.copy(slotDurationMs = 100))))
    }

    @Test
    fun waveformBandAndDurationAreBounded() {
        val waveform = defaults.session.waveform
        val bandAboveNyquist = defaults.copy(session = defaults.session.copy(waveform = waveform.copy(bandHighHz = 24_000.0)))
        assertEquals(setOf(FieldSettingField.WAVEFORM_BAND), violatedFields(bandAboveNyquist))
        val tooLong = defaults.copy(session = defaults.session.copy(waveform = waveform.copy(durationS = 0.25)))
        assertTrue(FieldSettingField.WAVEFORM_DURATION in violatedFields(tooLong))
    }

    @Test
    fun kotlinOwnedChecksCoverNameLengthCaptureSourceChainAndNegativeDurations() {
        val invalid = defaults.copy(
            session = defaults.session.copy(scheduleLeadTimeMs = -1, classifierChainJson = " "),
            device = defaults.device.copy(
                phoneName = "x".repeat(identityConfiguration.phoneNameMaximumCharacters + 1),
                captureSourceWireName = "loudspeaker",
                relayUrl = "",
            ),
        )
        assertEquals(
            setOf(
                FieldSettingField.SCHEDULE_LEAD_TIME_MS, FieldSettingField.CLASSIFIER_CHAIN_JSON, FieldSettingField.PHONE_NAME,
                FieldSettingField.CAPTURE_SOURCE, FieldSettingField.RELAY_URL,
            ),
            violatedFields(invalid),
        )
    }

    @Test
    fun malformedClassifierChainIsRejectedByTheRustParser() {
        val malformedChain = defaults.copy(session = defaults.session.copy(classifierChainJson = """{"not":"a chain"}"""))
        assertEquals(setOf(FieldSettingField.CLASSIFIER_CHAIN_JSON), violatedFields(malformedChain))
    }

    @Test
    fun limitsComeFromRust() {
        assertEquals(2_000L, validator.limits.periodicRoundIntervalMinimumMs)
        assertEquals(identityConfiguration.phoneNameMaximumCharacters, validator.limits.phoneNameMaximumCharacters)
    }
}
