package com.minimappr.field.ui.settings

import com.minimappr.field.models.FieldModelMemberIds

/**
 * Screen-only control ranges. Validity bounds come from
 * `FieldSettingsValidator.limits`; these fill the sides the validator leaves
 * open (a slider needs both ends) and set step sizes.
 */
data class FieldSettingsScreenConfiguration(
    /** Upper end of the round-interval slider; Rust sets only the minimum. A minute is past any useful re-sync rate. */
    val periodicRoundIntervalSliderMaximumMs: Long = 60_000L,
    val periodicRoundIntervalSliderStepMs: Long = 1_000L,
    /** Quietest chirp offered; Rust sets only the 0 dBFS ceiling. Below about -30 dBFS a chirp is lost in room noise at a few metres. */
    val chirpPeakSliderMinimumDbfs: Double = -30.0,
    val chirpPeakSliderStepDbfs: Double = 1.0,
    val airTemperatureSliderStepC: Double = 1.0,
    /** Band slider snaps to this so two-digit kHz labels stay readable. */
    val chirpBandSliderStepHz: Double = 500.0,
    /** Classifier thresholds: never 0 (every frame) or 1 (nothing passes). */
    val confidenceThresholdMinimum: Double = 0.05,
    val confidenceThresholdMaximum: Double = 0.95,
    val confidenceThresholdStep: Double = 0.05,
    /**
     * Title for a run member plus its chain stages, shown on the one switch
     * that toggles them together. YAMNet runs on the phone only to feed the
     * drone head, so its group is "Drone detection".
     */
    val modelGroupTitlesByRootMemberId: Map<String, String> = mapOf(
        FieldModelMemberIds.BIRDNET to "Bird species",
        FieldModelMemberIds.YAMNET to "Drone detection",
    ),
)
