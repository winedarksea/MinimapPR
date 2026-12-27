package com.minimappr.field.ui.start

import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.ui.WI_FI
import com.minimappr.field.ui.settings.FieldSettingsUserFacingText

/*
 * Every fixed piece of Start / Join / Host / session-entry copy in one file.
 * The project has no Compose resources dependency, so these objects stand
 * in for string resources; screens and presentation code read only these.
 * Step and failure wording lives in SessionEntryProgressText.kt
 * (a `when` per enum, kept next to the mapping it documents).
 */

/** Start-screen copy. */
object StartScreenCopy {
    const val TITLE = "MinimapPR Field"
    const val JOIN_TITLE = "Join a session"
    const val HOST_TITLE = "Host a session"
    const val TOGETHER_HEADER = "Listen with other phones"
    const val TOGETHER_EXPLANATION = "Several phones can locate a sound."
    const val LISTEN_TITLE = "Start listening"
    const val LISTEN_EXPLANATION = "On this phone only."
    const val LISTEN_WITHOUT_NAMES_TITLE = "Listen without names"

    /** A run looks for its models only when it starts. */
    const val LISTEN_WITHOUT_NAMES_EXPLANATION = "Sounds are noticed but not named. Once a model is ready, start again to get names."

    fun soundNoun(category: FieldReportableSoundCategory): String = when (category) {
        FieldReportableSoundCategory.BIRDS -> "birds"
        FieldReportableSoundCategory.DRONE -> "drones"
        FieldReportableSoundCategory.GUNSHOT_EXPLOSION -> "gunshots"
    }

    /** "Sounds to report: birds, drones and gunshots", titled like the screen that a tap opens; [notReady] lack a model. */
    fun chosenSounds(naming: List<String>, notReady: List<String>): String = FieldSettingsUserFacingText.SOUND_CATEGORIES_SECTION + ": " + when {
        naming.isEmpty() -> "${inWords(notReady)} (not ready)"
        notReady.isEmpty() -> inWords(naming)
        else -> "${inWords(naming)}. Not ready: ${inWords(notReady)}"
    }

    private fun inWords(soundNouns: List<String>): String =
        if (soundNouns.size < 2) soundNouns.joinToString() else "${soundNouns.dropLast(1).joinToString()} and ${soundNouns.last()}"

    const val CHANGE_SOUNDS = "Change"

    /** After "double tap to". */
    const val CHANGE_SOUNDS_SPOKEN = "change the sounds"
    const val SETTINGS = "Settings"
}

/** Join screen copy. */
object JoinScreenCopy {
    const val TITLE = "Join a session"
    const val NEARBY_HEADER = "Sessions on this $WI_FI"
    const val NEARBY_SUPPORTING = "Tap one to join."
    const val CODE_HEADER = "Enter a code"
    const val CODE_SUPPORTING = "For a session hosted over cellular. The host's screen shows the code."
    const val CODE_LABEL = "Join code"
    const val CODE_SUBMIT = "Join with code"
    const val ADVANCED_SHOW = "Advanced"
    const val ADVANCED_HIDE = "Hide advanced"
    const val ADDRESS_LABEL = "Enter address"
    const val ADDRESS_SUPPORTING = "If the session doesn't appear above (some networks block discovery), type the host's IP address and port."
    const val ADDRESS_SUBMIT = "Join address"
}

/** The Join screen's empty state: what the host has to do for a row to appear. */
object JoinEmptyStateText {
    const val TITLE = "No sessions on this $WI_FI yet"
    const val MESSAGE =
        "Ask the host to tap Host a session → Host over $WI_FI, on the same $WI_FI or hotspot. " +
            "It appears here by the host's phone name. For a cellular session, enter the host's code below."
}

/** Card copy from the plan's Host design; wording is load-bearing (cellular is honest about earshot). */
object HostChoiceCopy {
    const val WIFI_TITLE = "Over $WI_FI"
    val wifiReasons = listOf(
        "No mobile data, works with no cell signal.",
        "Everyone must be on the same $WI_FI or hotspot.",
    )
    const val WIFI_ACTION = "Host over $WI_FI"
    const val CELLULAR_TITLE = "Over cellular"
    const val CELLULAR_ACTION = "Host over cellular"
    val cellularReasons = listOf(
        "No shared $WI_FI needed, works anywhere with signal.",
        "Uses a little mobile data.",
        "Phones still need to be within earshot of each other to locate sounds.",
    )
    const val READY_LABEL = "Ready"
    const val BLOCKED_LABEL = "Not ready"
    const val CHECKING_LABEL = "Checking"
}

/** Buttons shared by the start-flow screens. */
object StartFlowCommonText {
    const val CANCEL = "Cancel"
    const val TRY_AGAIN = "Try again"
    const val SETTINGS = "Settings"
    const val DOWNLOAD = "Download"
    const val RETRY = "Retry"
    const val DETAILS = "Details"
    const val HIDE_DETAILS = "Hide details"
}

const val HOST_SCREEN_TITLE = "Host a session"

const val NEEDS_APP_UPDATE_TEXT = "Needs app update"

/** "3 phones" / "1 phone". */
fun phoneCountText(phoneCount: Int): String = if (phoneCount == 1) "1 phone" else "$phoneCount phones"
