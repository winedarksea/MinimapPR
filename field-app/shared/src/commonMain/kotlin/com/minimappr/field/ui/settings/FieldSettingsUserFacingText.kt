package com.minimappr.field.ui.settings

/**
 * Fixed Settings-screen copy in one place (the project has no Compose
 * resources dependency, so this stands in for string resources). Model
 * state and byte-size wording stays in FieldModelStateLabels.kt; licence
 * texts and library notices are data, not copy.
 */
object FieldSettingsUserFacingText {
    // Screen
    const val TITLE = "Settings"
    const val BACK = "← Back"
    const val JOINED_SESSION_EXPLANATION = "You joined this session, so the host sets chirps and models for everyone."
    const val SET_BY_HOST = "Set by host"
    const val ADVANCED_SHOW = "Advanced"
    const val ADVANCED_HIDE = "Hide advanced"

    // This phone
    const val PHONE_SECTION = "This phone"
    const val PHONE_NAME_LABEL = "Phone name"
    fun phoneNameSupporting(length: Int, maximum: Int) = "Shown to other phones. $length/$maximum"

    // Models
    const val MODELS_SECTION = "Models"
    const val WAITING_FOR_HOST_MODELS = "Waiting for the host's model settings."
    const val CONFIDENCE_THRESHOLD = "Confidence threshold"
    const val DOWNLOAD = "Download"
    const val CANCEL_DOWNLOAD = "Cancel"
    const val DELETE_DOWNLOAD = "Delete download"
    fun modelsOnThisPhone(totalBytesText: String) = "On this phone: $totalBytesText"
    fun licenceLine(licenceName: String, attribution: String) = "Licence: $licenceName. $attribution"
    fun chainUnreadable(detail: String) = "Saved model chain could not be read: $detail"

    // Chirps
    const val CHIRPS_SECTION = "Chirps"
    const val CHIRPS_SUPPORTING = "Phones chirp to measure distances and keep their clocks in step."
    const val WAITING_FOR_HOST_CHIRPS = "Waiting for the host's chirp settings."
    const val VOLUME = "Volume"
    const val SCHEDULE = "Schedule"
    const val SILENT_UNTIL_NEEDED = "Silent until needed"
    const val SILENT_UNTIL_NEEDED_SUPPORTING = "Chirp only when a phone joins or loses sync"
    const val PERIODIC = "Periodic"
    const val PERIODIC_SUPPORTING = "Chirp every round interval"
    const val ROUND_INTERVAL = "Round interval"
    const val AIR_TEMPERATURE = "Air temperature"
    const val BAND = "Band"
    const val WAVEFORM = "Waveform"
    const val WAVEFORM_UP_DOWN_HYPERBOLIC = "Up-down hyperbolic sweep"
    const val WAVEFORM_HYPERBOLIC = "Hyperbolic sweep"
    const val WAVEFORM_LINEAR = "Linear sweep"

    // Connection
    const val CONNECTION_SECTION = "Connection"
    const val MOBILE_DATA_DOWNLOADS = "Download models on mobile data"
    const val MOBILE_DATA_DOWNLOADS_SUPPORTING = "Off: model downloads wait for Wi-Fi"
    const val RELAY_ADDRESS_LABEL = "Relay address (cellular sessions)"
    const val RELAY_ADDRESS_PLACEHOLDER = "Built-in relay"
    const val RELAY_ADDRESS_SUPPORTING = "Leave empty for the built-in relay"

    // About
    const val ABOUT_SECTION = "About"
    const val ABOUT_MODELS = "Models"
    const val OPEN_SOURCE_LIBRARIES = "Open-source libraries"
    const val DEVELOPER_TOOLS = "Developer tools"
    const val CHIRP_LAB = "Chirp lab"
    const val SYNC_STATUS_PANEL = "Sync status panel"
    fun appVersion(versionText: String) = "MinimapPR Field $versionText"
    fun showLicence(name: String) = "Show $name"
    fun hideLicence(name: String) = "Hide $name"
}
