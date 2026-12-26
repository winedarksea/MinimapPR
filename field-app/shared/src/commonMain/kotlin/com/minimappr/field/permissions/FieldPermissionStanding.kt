package com.minimappr.field.permissions

/** The runtime permissions Field can ask for. Only [MICROPHONE] is needed to listen alone. */
enum class FieldRuntimePermission(val wireName: String) {
    MICROPHONE("microphone"),
    NOTIFICATIONS("notifications"),

    /** Precise or approximate: either is a complete answer. */
    LOCATION("location"),
    LOCAL_NETWORK("local_network"),
    MOTION("motion"),
}

/** What Android says right now. */
data class FieldPermissionReading(
    /** False when this Android version (or target SDK) has no such runtime permission. */
    val existsOnThisAndroid: Boolean,
    val granted: Boolean,
    /** `shouldShowRequestPermissionRationale`: false before the first request AND after a permanent denial. */
    val androidSuggestsExplaining: Boolean,
)

/** What this app remembers, because Android's own answer is ambiguous. Everything is forgotten on a grant. */
data class FieldPermissionMemory(
    /** A request came back refused (also when the user only swiped the dialog away). */
    val refusedBefore: Boolean = false,
    /** Android once suggested explaining, i.e. the user really tapped "Don't allow". */
    val androidOnceSuggestedExplaining: Boolean = false,
    /** "Not now" on this app's own card for an optional permission. */
    val offerDeclined: Boolean = false,
) {
    fun afterReading(reading: FieldPermissionReading): FieldPermissionMemory = when {
        reading.granted -> FieldPermissionMemory()
        reading.androidSuggestsExplaining -> copy(androidOnceSuggestedExplaining = true)
        else -> this
    }

    /** In Android's settings the user may have picked "Ask every time": whether asking works is open again. */
    fun afterReturningFromSystemSettingsStillRefused(): FieldPermissionMemory =
        copy(refusedBefore = true, androidOnceSuggestedExplaining = false)
}

enum class FieldPermissionStanding {
    NOT_NEEDED_ON_THIS_ANDROID,
    GRANTED,
    NOT_ASKED,
    REFUSED_CAN_ASK_AGAIN,

    /** Refused, but the dialog may only have been swiped away: offer both another try and Android's settings. */
    REFUSED_MAYBE_FOR_GOOD,

    /** Android will not show the dialog again; only its settings help. */
    REFUSED_FOR_GOOD,
    ;

    val isUsable: Boolean get() = this == GRANTED || this == NOT_NEEDED_ON_THIS_ANDROID
    val askingAgainCanHelp: Boolean get() = this == NOT_ASKED || this == REFUSED_CAN_ASK_AGAIN || this == REFUSED_MAYBE_FOR_GOOD
    val systemSettingsCanHelp: Boolean get() = this == REFUSED_MAYBE_FOR_GOOD || this == REFUSED_FOR_GOOD
}

fun fieldPermissionStanding(reading: FieldPermissionReading, memory: FieldPermissionMemory): FieldPermissionStanding = when {
    !reading.existsOnThisAndroid -> FieldPermissionStanding.NOT_NEEDED_ON_THIS_ANDROID
    reading.granted -> FieldPermissionStanding.GRANTED
    reading.androidSuggestsExplaining -> FieldPermissionStanding.REFUSED_CAN_ASK_AGAIN
    memory.androidOnceSuggestedExplaining -> FieldPermissionStanding.REFUSED_FOR_GOOD
    memory.refusedBefore -> FieldPermissionStanding.REFUSED_MAYBE_FOR_GOOD
    else -> FieldPermissionStanding.NOT_ASKED
}
