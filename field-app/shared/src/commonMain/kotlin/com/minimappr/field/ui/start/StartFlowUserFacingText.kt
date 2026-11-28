package com.minimappr.field.ui.start

/*
 * Every fixed piece of Start / Join / Host / session-entry copy in one file.
 * The project has no Compose resources dependency, so these objects stand
 * in for string resources; screens and presentation code read only these.
 * Step and failure wording lives in SessionEntryProgressText.kt
 * (a `when` per enum, kept next to the mapping it documents).
 */

/** Start-screen copy: one line of explanation per choice. */
object StartScreenCopy {
    const val TITLE = "MinimapPR Field"
    const val JOIN_TITLE = "Join a session"
    const val JOIN_EXPLANATION = "Listen together with phones that are already in a session."
    const val HOST_TITLE = "Host a session"
    const val HOST_EXPLANATION = "Start a session other phones can join, over Wi-Fi or cellular."
    const val SOLO_TITLE = "Listen solo"
    const val SOLO_EXPLANATION = "Name the birds this phone hears, no other phones needed."
    const val SETTINGS = "Settings"
}

/** Join screen copy. */
object JoinScreenCopy {
    const val TITLE = "Join a session"
    const val NEARBY_HEADER = "Sessions on this Wi-Fi"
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
    const val TITLE = "No sessions on this Wi-Fi yet"
    const val MESSAGE =
        "Ask the host to tap Host a session → Over Wi-Fi on the same Wi-Fi or hotspot. " +
            "It appears here by the host's phone name. For a cellular session, enter the host's code below."
}

/** Card copy from the plan's Host design; wording is load-bearing (cellular is honest about earshot). */
object HostChoiceCopy {
    const val WIFI_TITLE = "Over Wi-Fi"
    val wifiReasons = listOf(
        "No mobile data, works with no cell signal.",
        "Everyone must be on the same Wi-Fi or hotspot.",
    )
    const val CELLULAR_TITLE = "Over cellular"
    val cellularReasons = listOf(
        "No shared Wi-Fi needed, works anywhere with signal.",
        "Uses a little mobile data.",
        "Phones still need to be within earshot of each other to locate birds.",
    )
    const val READY_LABEL = "Ready"
    const val BLOCKED_LABEL = "Not ready"
    const val CHECKING_LABEL = "Checking"
}

/** Buttons shared by the start-flow screens. */
object StartFlowCommonText {
    const val BACK = "← Back"
    const val CANCEL = "Cancel"
    const val TRY_AGAIN = "Try again"
    const val FAILED_BACK = "Back"
    const val SETTINGS = "Settings"
    const val DOWNLOAD = "Download"
    const val RETRY = "Retry"
}

const val HOST_SCREEN_TITLE = "Host a session"

const val NEEDS_APP_UPDATE_TEXT = "Needs app update"

/** "3 phones" / "1 phone". */
fun phoneCountText(phoneCount: Int): String = if (phoneCount == 1) "1 phone" else "$phoneCount phones"
