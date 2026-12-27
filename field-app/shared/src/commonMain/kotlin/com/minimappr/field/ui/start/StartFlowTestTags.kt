package com.minimappr.field.ui.start

/** Stable tags for the Wave 4 Compose UI tests (start -> host -> live, start -> join row, settings). */
object StartFlowTestTags {
    const val START_SCREEN = "field-start"
    const val START_SETTINGS = "field-start-settings"
    const val START_JOIN = "field-start-join"
    const val START_HOST = "field-start-host"
    const val START_SOLO = "field-start-solo"
    const val START_BANNER = "field-start-banner"
    /** Which sounds are named, and the way to their choice. */
    const val START_SOUNDS = "field-start-sounds"
    const val SOUND_CHOICE_SCREEN = "field-sound-choice"
    const val SOUND_CHOICE_BACK = "field-sound-choice-back"
    const val START_BANNER_ACTION = "field-start-banner-action"
    const val START_BANNER_PROGRESS = "field-start-banner-progress"
    const val START_BANNER_DETAILS_TOGGLE = "field-start-banner-details-toggle"
    const val START_BANNER_DETAIL = "field-start-banner-detail"

    const val JOIN_SCREEN = "field-join"
    const val JOIN_BACK = "field-join-back"
    const val JOIN_EMPTY = "field-join-empty"
    const val JOIN_CODE_INPUT = "field-join-code-input"
    const val JOIN_CODE_SUBMIT = "field-join-code-submit"
    const val JOIN_ADVANCED_TOGGLE = "field-join-advanced"
    const val JOIN_ADDRESS_INPUT = "field-join-address-input"
    const val JOIN_ADDRESS_SUBMIT = "field-join-address-submit"

    /** One Join list row; `stableId` is `DiscoveredSession.stableId`. */
    fun joinRow(stableId: String): String = "field-join-row-$stableId"

    /** Above the code field while joining by code cannot work (or may not). */
    const val JOIN_CELLULAR_NOTICE = "field-join-cellular-notice"
    const val JOIN_RELAY_SETUP = "field-join-relay-setup"

    const val HOST_SCREEN = "field-host"
    const val HOST_BACK = "field-host-back"
    const val HOST_WIFI = "field-host-wifi"
    const val HOST_CELLULAR = "field-host-cellular"
    const val HOST_WIFI_READINESS = "field-host-wifi-readiness"
    const val HOST_CELLULAR_READINESS = "field-host-cellular-readiness"

    /** The "why not ready" line under a Host card's readiness chip. */
    fun hostBlockedExplanation(readinessTag: String): String = "$readinessTag-why"

    const val HOST_RELAY_SETUP = "field-host-relay-setup"

    const val RELAY_SETUP_SCREEN = "field-relay-setup"
    const val RELAY_SETUP_BACK = "field-relay-setup-back"
    const val RELAY_SETUP_ADDRESS = "field-relay-setup-address"
    const val RELAY_SETUP_SAVE = "field-relay-setup-save"

    const val PREPARING_SCREEN = "field-entry-preparing"
    const val PREPARING_STEP = "field-entry-preparing-step"
    const val PREPARING_BACK = "field-entry-preparing-back"
    const val PREPARING_CANCEL = "field-entry-preparing-cancel"
    const val FAILED_SCREEN = "field-entry-failed"
    const val FAILED_REASON = "field-entry-failed-reason"
    const val FAILED_RETRY = "field-entry-failed-retry"
    const val FAILED_BACK = "field-entry-failed-back"

    /** Wraps the Live screen when the services-driven app shows it (Live's own tags are inside). */
    const val LIVE_CONTAINER = "field-app-live"
    const val DEVELOPER_TOOLS_SCREEN = "field-developer"
    const val DEVELOPER_TOOLS_BACK = "field-developer-back"
}
