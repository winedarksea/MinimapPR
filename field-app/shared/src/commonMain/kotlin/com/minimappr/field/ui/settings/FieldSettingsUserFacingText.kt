package com.minimappr.field.ui.settings

import com.minimappr.field.ui.NO_BREAK_SPACE
import com.minimappr.field.ui.WI_FI

/**
 * Fixed Settings-screen copy in one place (the project has no Compose
 * resources dependency, so this stands in for string resources). Model
 * state and byte-size wording stays in FieldModelStateLabels.kt; licence
 * texts and library notices are data, not copy.
 */
object FieldSettingsUserFacingText {
    // Screen
    const val TITLE = "Settings"
    const val JOINED_SESSION_EXPLANATION = "You joined this session, so the host sets chirps and models for everyone."
    const val SET_BY_HOST = "Set by host"
    const val APPLIES_NEXT_SESSION = "Applies next session"
    const val ADVANCED_SHOW = "Advanced"
    const val ADVANCED_HIDE = "Hide advanced"

    // This phone
    const val PHONE_SECTION = "This phone"
    /** Field label to reason: this is shown far from the fields. */
    fun notSavedOnLeaving(reasonsByField: List<Pair<String, String>>) =
        "Not saved. ${reasonsByField.joinToString(" ") { (label, reason) -> "$label: ${reason.trimEnd('.')}." }} Correct it, or leave again to keep it as it was."

    const val PHONE_NAME_LABEL = "Phone name"
    fun phoneNameSupporting(length: Int, maximum: Int) = "Shown to other phones. $length/$maximum"
    const val FLAG_UNUSUAL_SPECIES = "Flag birds unusual here"
    const val FLAG_UNUSUAL_SPECIES_SUPPORTING =
        "Greys out and marks any species the range model says is unlikely at your location this week, in its place in the list. " +
            "With a low score it is marked uncertain."
    const val REGIONAL_STATUS_OFF = "Off: every species is shown the same way."
    const val REGIONAL_STATUS_NO_MODEL = "Range model not downloaded: nothing is flagged."
    const val REGIONAL_STATUS_NO_LOCATION = "No location yet: nothing is flagged."
    fun regionalStatusUsingLocation(ageMinutes: Long, approximate: Boolean): String {
        val age = when {
            ageMinutes < 1 -> "just now"
            ageMinutes < MINUTES_PER_HOUR -> "$ageMinutes${NO_BREAK_SPACE}min ago"
            ageMinutes < MINUTES_PER_DAY -> "${ageMinutes / MINUTES_PER_HOUR}${NO_BREAK_SPACE}h ago"
            else -> "${ageMinutes / MINUTES_PER_DAY}${NO_BREAK_SPACE}d ago"
        }
        return "Using location from $age" + if (approximate) " (approximate)" else ""
    }
    private const val MINUTES_PER_HOUR = 60L
    private const val MINUTES_PER_DAY = 1_440L

    // Sound categories (and the models each one runs)
    const val SOUND_CATEGORIES_SECTION = "Sounds to report"
    const val WAITING_FOR_HOST_MODELS = "Waiting for the host's sound settings."
    const val BIRDS_CATEGORY = "Birds"
    const val BIRDS_CATEGORY_SUPPORTING = "Bird species by song and call."
    const val DRONE_CATEGORY = "Drones"
    const val DRONE_CATEGORY_SUPPORTING = "Drone and aircraft engines. Alerts when heard."
    const val GUNSHOT_EXPLOSION_CATEGORY = "Gunshots and explosions"
    const val GUNSHOT_EXPLOSION_CATEGORY_SUPPORTING =
        "Experimental: gunshots, explosions, fireworks and sirens, not yet tested on recordings. Alerts when heard."
    fun soundsAndModelsOnThisPhone(totalBytesText: String) = "Each kind of sound needs a model, downloaded once. Models on this phone: $totalBytesText"
    const val CONFIDENCE_THRESHOLD = "Confidence threshold"
    const val MODEL_RUNS = "Runs"
    const val MODEL_DOES_NOT_RUN = "Off"
    const val DOWNLOAD = "Download"
    const val CANCEL_DOWNLOAD = "Cancel"
    const val DELETE_DOWNLOAD = "Delete download"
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
    const val MOBILE_DATA_DOWNLOADS_SUPPORTING = "Off: model downloads wait for $WI_FI"
    const val RELAY_ADDRESS_SHORT_LABEL = "Relay address"
    const val RELAY_ADDRESS_LABEL = "$RELAY_ADDRESS_SHORT_LABEL (cellular sessions)"
    const val RELAY_ADDRESS_PLACEHOLDER = "https://relay.example.org"
    const val RELAY_ADDRESS_SUPPORTING = "Needed to host or join over cellular; there is no built-in relay. Leave empty for $WI_FI sessions only."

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
