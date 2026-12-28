package com.minimappr.field.ui.live

import com.minimappr.field.classify.FieldRegionalMark
import com.minimappr.field.ui.NO_BREAK_SPACE
import com.minimappr.field.ui.WI_FI

import kotlin.math.roundToLong

private const val SECONDS_PER_MINUTE = 60.0
private const val SECONDS_PER_HOUR = 3_600.0
private const val MICROSECONDS_PER_SECOND = 1e6
private const val MILLISECONDS_PER_SECOND = 1e3
private const val ONE_DECIMAL = 10.0

/**
 * Every fixed piece of Live-screen copy in one place (the project has no
 * Compose resources dependency, so this stands in for string resources).
 * Interpolated wording that depends on geometry (bearings, distances, ages)
 * stays next to its formatter in `LiveSpeciesCards` / `LiveCoupleBearingWording`.
 */
object LiveUserFacingText {
    // Header
    const val STOP = "Stop"
    const val STOP_QUESTION_TITLE = "Stop for everyone?"
    const val STOP_FOR_EVERYONE = "Stop"
    const val KEEP_LISTENING = "Keep listening"
    fun stopQuestion(connectedPhoneCount: Int): String = when (connectedPhoneCount) {
        1 -> "This phone hosts the session. If you stop, the other phone loses its connection to it."
        else -> "This phone hosts the session. If you stop, the $connectedPhoneCount other phones lose their connection to it."
    }
    const val SETTINGS = "Settings"
    const val SOLO = "Solo"
    const val INVITE = "Invite"
    const val HIDE_INVITE = "Hide invite"

    /** The run failed: whatever the title said before, no sound is coming in. */
    const val NOT_LISTENING = "Not listening"

    /** Connected to this phone right now, this phone not included. */
    fun phonesConnected(connectedPeerCount: Int): String = when (connectedPeerCount) {
        0 -> "No phones connected"
        1 -> "1 phone connected"
        else -> "$connectedPeerCount phones connected"
    }

    /** Browsers are named only when there are some: most sessions never have one. */
    fun phonesAndBrowsersConnected(connectedPhoneCount: Int, connectedBrowserCount: Int): String {
        if (connectedBrowserCount == 0) return phonesConnected(connectedPhoneCount)
        val browsers = if (connectedBrowserCount == 1) "1 browser" else "$connectedBrowserCount browsers"
        val phones = if (connectedPhoneCount == 1) "1 phone" else "$connectedPhoneCount phones"
        return if (connectedPhoneCount == 0) "$browsers connected" else "$phones and $browsers connected"
    }
    const val STARTING_TITLE = "Starting…"
    const val HOSTING_ROLE = "Hosting"
    const val JOINING_ROLE = "Joining"
    const val WIFI_TRANSPORT = WI_FI
    const val CELLULAR_TRANSPORT = "Cellular"
    const val TRANSPORT_SEPARATOR = "${NO_BREAK_SPACE}· "
    const val THIS_PHONE = "this phone"
    fun joinedRole(hostName: String) = "Joined $hostName"
    fun phoneSynced(name: String) = "$name synced"
    fun phoneNotSynced(name: String) = "$name not synced yet"

    // Headline
    const val NO_SOUND_NAMED_YET = "No sound named yet."

    // Species cards
    fun lastPlaced(age: String?, where: String) = "last placed${if (age == null) ", time unknown" else " $age"}, $where"
    fun morePlaces(count: Int) = if (count == 1) "and 1 more place" else "and $count more places"
    const val DETAIL_SHOWN = "Details shown"
    const val DETAIL_HIDDEN = "Details hidden"
    fun score(text: String) = "Score $text"
    const val UNUSUAL_HERE = "Unusual here: check before trusting"
    const val UNCERTAIN_HERE = "Uncertain: low score, and rare here at this time of year"
    /** Also for a located one: nobody knows that it is a bird. */
    const val UNIDENTIFIED_SOUND = "Unidentified sound"
    const val UNUSUAL_HERE_NOTIFICATION_SUFFIX = " (unusual here)"
    const val UNCERTAIN_NOTIFICATION_SUFFIX = " (uncertain)"
    /** The reasons go in the notification's text: its title is cut off first. */
    const val UNCERTAIN_NOTIFICATION_REASONS = "low score, and rare here now"
    fun bestAndLastConfidence(best: String, last: String) = "$best best · $last last"

    /** In place of an age when the call cannot be placed on the session clock. */
    const val RECEIVED_TIME_UNKNOWN = "received, time unknown"

    // Status line
    const val LISTENING = "Listening"
    const val ONE_PHONE_CANNOT_LOCATE = "One phone names sounds but can't tell where they are. Two show directions, three can locate."
    const val STARTING_SESSION = "Starting session…"
    const val TWO_PHONES_PLACED = "2 phones placed — showing directions. Add a third to locate sounds."
    const val WAITING_FOR_PHONES = "Listening. Waiting for phones to join."
    const val CONNECTING_TO_HOST = "Listening. Connecting to the host…"
    fun phonesReadyToLocate(placedPhoneCount: Int) = "$placedPhoneCount phones placed — ready to locate sounds."
    fun phonesPlacedNotReadyToLocate(placedPhoneCount: Int) = "$placedPhoneCount phones placed — not ready to locate sounds."
    fun syncingWithOtherPhones(otherPhoneCount: Int) =
        "Listening. Syncing with $otherPhoneCount other ${if (otherPhoneCount == 1) "phone" else "phones"}…"

    // Status details: transport, clocks, layout, last call (each from its own fields)
    const val RELAY_SESSION_CAP_REACHED = "Cloud relay limit reached for this session: it will not reconnect. Start a new session to use the relay again"
    const val CLOCKS_SYNCED = "Clocks synced"
    fun clocksSyncedWorst(worstSigma: String) = "Clocks synced · worst ±$worstSigma from the reference phone"
    fun clocksLoose(worstSigma: String) = "Clocks loosely synced · worst ±$worstSigma from the reference phone"
    fun clocksNotSynced(phoneNames: List<String>) = "Clock not synced: ${phoneNames.joinToString(", ")}"
    fun clockSigma(sigmaSeconds: Double, microsecondDisplayBelowSeconds: Double): String =
        if (sigmaSeconds < microsecondDisplayBelowSeconds) {
            "${(sigmaSeconds * MICROSECONDS_PER_SECOND).roundToLong()}${NO_BREAK_SPACE}µs"
        } else {
            "${(sigmaSeconds * MILLISECONDS_PER_SECOND * ONE_DECIMAL).roundToLong() / ONE_DECIMAL}${NO_BREAK_SPACE}ms"
        }
    const val LAYOUT_NOT_RANGED = "Phone layout not ranged yet"
    const val THIS_PHONE_NOT_PLACED = "This phone is not placed yet: waiting for a chirp round"
    fun layoutFresh(age: String) = "Layout ranged $age"
    fun layoutStale(age: String) = "Layout ranged $age: out of date, waiting for a new chirp round"
    fun layoutPairOnly(age: String) = "Layout ranged $age · 2 phones give directions; a third is needed for a fix"
    fun phonesInALine(phoneToMove: String) = "Phones nearly in a line: move $phoneToMove a few steps sideways, off the line"
    const val LAST_CALL_LOCATED = "located"
    const val LAST_CALL_DIRECTION_ONLY = "direction only"
    const val LAST_CALL_HEARD_ONLY = "heard only"
    const val LAST_CALL_HEARD_ONLY_SCORE_TOO_LOW = "heard only (score too low to locate)"
    fun lastCall(age: String?, result: String) = if (age == null) "Last call: $result" else "Last call $age: $result"

    /** "just now", "12 s ago", "3 min ago", "2 h ago"; a negative age (clock just behind) reads "just now". */
    fun age(ageSeconds: Double): String = when {
        ageSeconds < 1.0 -> "just now"
        ageSeconds < SECONDS_PER_MINUTE -> "${ageSeconds.toInt()}${NO_BREAK_SPACE}s ago"
        ageSeconds < SECONDS_PER_HOUR -> "${(ageSeconds / SECONDS_PER_MINUTE).toInt()}${NO_BREAK_SPACE}min ago"
        else -> "${(ageSeconds / SECONDS_PER_HOUR).toInt()}${NO_BREAK_SPACE}h ago"
    }

    // Problem chips
    const val PHONE_WARM = "Phone warm: not naming sounds"
    const val SPEAKER_MUTED = "Speaker muted or too quiet"
    const val CONNECTION_LOST = "Connection lost"
    fun noSoundsSharedWithBrowsers(connectedBrowserCount: Int) =
        if (connectedBrowserCount == 1) "A browser is connected. No sounds are shared with it" else "$connectedBrowserCount browsers are connected. No sounds are shared with them"
    const val PARTNER_FALLBACK_NAME = "Partner"
    fun modelMissing(modelNoun: String) = "$modelNoun missing"
    fun modelFailedToLoad(modelNoun: String) = "$modelNoun failed to load"
    fun partnerSpeakerMuted(partnerName: String) = "$partnerName: speaker muted or too quiet"
    fun sessionStopped(reason: String) = "Stopped: $reason"

    // Scene hints
    const val MIRRORED_DIRECTION_HINT = "A direction from two phones is drawn on both sides: they can't tell which side of their line a sound is on."
    const val HEARD_NEARBY_HINT = "Rings mark phones that heard a sound with no direction."
    const val HEARD_AGAIN_WITHOUT_POSITION_HINT = "A sound heard again without a new position stays where it was last placed."
    const val RELATIVE_TO_PHONES = "Relative to phones"
    const val RELATIVE_TO_PHONES_SUPPORTING = "Not a compass map: up is not north."

    // Session details
    const val SESSION_DETAILS_HEADER = "Session details"
    const val PHONES_SEEN = "Phones seen this session:"

    // Species list
    const val DRONES_HEADER = "Drones"
    const val GUNSHOTS_EXPLOSIONS_HEADER = "Gunshots and explosions (experimental)"
    const val RECENT_CALLS_HEADER = "Recent calls"
    const val RECENT_CALLS_SUPPORTING = "By species. Tap one for its details."
    const val SHOW = "Show"
    const val HIDE = "Hide"
    /** [totalCount] is every row the picture still holds, not only the ones the cap hides. */
    fun showAllRecent(totalCount: Int) = "Show all recent ($totalCount)"
    const val SHOW_FEWER = "Show fewer"
    fun otherSoundsHeader(count: Int) = "Other sounds ($count)"

    // Invite card
    const val INVITE_TITLE = "Invite phones"
    const val INVITE_CODE_INSTRUCTION = "On the other phone: Join, then Enter a code."
    const val NEW_CODE = "New code"
    const val CODE_EXPIRED = "Code expired"
    const val WIFI_JOIN_ADDRESSES_INTRO = "If it doesn't appear, they can open Join → Advanced → Enter address and type:"
    fun wifiSessionVisibleUnderJoin(sessionName: String) = "Others on this $WI_FI will see '$sessionName' under Join."
    fun codeExpiresIn(minutes: Long, paddedSeconds: String) = "Expires in $minutes:$paddedSeconds"
    fun wrongAttempts(failedAttempts: Int, maximumFailedAttempts: Int) =
        "$failedAttempts of $maximumFailedAttempts wrong ${if (maximumFailedAttempts == 1) "attempt" else "attempts"}"
}

/** A mark in words, the same on every screen; null when there is nothing to say. */
fun FieldRegionalMark.text(): String? = when (this) {
    FieldRegionalMark.NONE -> null
    FieldRegionalMark.UNUSUAL -> LiveUserFacingText.UNUSUAL_HERE
    FieldRegionalMark.UNCERTAIN -> LiveUserFacingText.UNCERTAIN_HERE
}
