package com.minimappr.field.settings

import com.minimappr.field.FieldIdentityConfiguration
import com.minimappr.field.chirplab.ChirpLabCaptureSource

/**
 * Checks Rust never sees: Kotlin-side types and shell-only values. Any
 * [FieldSettingsValidator] (the temporary mirror and the Wave 2 Rust-backed
 * one) runs these alongside the mesh-tuning checks.
 */
object FieldKotlinOwnedSettingsChecks {
    fun violations(settings: FieldUserSettings, identityConfiguration: FieldIdentityConfiguration): List<FieldSettingViolation> =
        buildList {
            val session = settings.session
            val device = settings.device
            // Rust takes these as u64; a negative Long would wrap to a huge value on conversion.
            if (session.periodicRoundIntervalMs < 0) add(violation(FieldSettingField.PERIODIC_ROUND_INTERVAL_MS, "must not be negative"))
            if (session.scheduleLeadTimeMs < 0) add(violation(FieldSettingField.SCHEDULE_LEAD_TIME_MS, "must not be negative"))
            if (session.slotDurationMs < 0) add(violation(FieldSettingField.SLOT_DURATION_MS, "must not be negative"))
            if (session.classifierChainJson.isBlank()) {
                add(violation(FieldSettingField.CLASSIFIER_CHAIN_JSON, "classifier chain JSON is empty"))
            }
            if (session.reportableSoundCategories.isEmpty()) {
                add(violation(FieldSettingField.REPORTABLE_SOUND_CATEGORIES, "choose at least one kind of sound to report"))
            }
            if (device.phoneName.length > identityConfiguration.phoneNameMaximumCharacters) {
                add(violation(FieldSettingField.PHONE_NAME, "longer than ${identityConfiguration.phoneNameMaximumCharacters} characters"))
            }
            val captureSourceWireName = device.captureSourceWireName
            if (captureSourceWireName != null && ChirpLabCaptureSource.fromWireName(captureSourceWireName) == null) {
                add(violation(FieldSettingField.CAPTURE_SOURCE, "unknown capture source \"$captureSourceWireName\""))
            }
            val relayUrl = device.relayUrl
            if (relayUrl != null && relayUrl.isBlank()) {
                add(violation(FieldSettingField.RELAY_URL, "blank relay address (use none for the build default)"))
            }
        }

    private fun violation(field: FieldSettingField, detail: String) = FieldSettingViolation(field, detail)
}
