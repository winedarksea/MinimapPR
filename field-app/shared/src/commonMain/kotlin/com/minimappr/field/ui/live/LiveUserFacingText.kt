package com.minimappr.field.ui.live

/**
 * Every fixed piece of Live-screen copy in one place (the project has no
 * Compose resources dependency, so this stands in for string resources).
 * Interpolated wording that depends on geometry (bearings, distances, ages)
 * stays next to its formatter in `LiveSpeciesCards` / `LiveCoupleBearingWording`.
 */
object LiveUserFacingText {
    // Header
    const val STOP = "Stop"
    const val SETTINGS = "Settings"
    const val LISTENING_SOLO_TITLE = "Listening solo"
    const val STARTING_TITLE = "Starting…"
    const val HOSTING_ROLE = "Hosting"
    const val JOINING_ROLE = "Joining"
    const val WIFI_TRANSPORT = "Wi-Fi"
    const val CELLULAR_TRANSPORT = "Cellular"
    const val TRANSPORT_SEPARATOR = " · "
    const val THIS_PHONE = "this phone"
    fun joinedRole(hostName: String) = "Joined $hostName"
    fun phoneSynced(name: String) = "$name synced"
    fun phoneNotSynced(name: String) = "$name not synced yet"

    // Species cards
    const val UNUSUAL_HERE = "Unusual here: check before trusting"
    const val UNUSUAL_HERE_NOTIFICATION_SUFFIX = " (unusual here)"
    fun bestAndLastConfidence(best: String, last: String) = "$best best · $last last"

    // Status line
    const val LISTENING = "Listening"
    const val STARTING_SESSION = "Starting session…"
    const val TWO_PHONES_SYNCED = "2 phones synced — showing directions. Add a third to pinpoint."
    const val WAITING_FOR_PHONES = "Listening. Waiting for phones to join."
    const val CONNECTING_TO_HOST = "Listening. Connecting to the host…"
    fun phonesSyncedPinpointing(syncedPhoneCount: Int) = "$syncedPhoneCount phones synced — pinpointing."
    fun syncingWithOtherPhones(otherPhoneCount: Int) =
        "Listening. Syncing with $otherPhoneCount other ${if (otherPhoneCount == 1) "phone" else "phones"}…"

    // Problem chips
    const val PHONE_WARM = "Phone warm: not naming sounds"
    const val SPEAKER_MUTED = "Speaker muted or too quiet"
    const val CONNECTION_LOST = "Connection lost"
    const val PARTNER_FALLBACK_NAME = "Partner"
    fun modelMissing(modelNoun: String) = "$modelNoun missing"
    fun modelFailedToLoad(modelNoun: String) = "$modelNoun failed to load"
    fun partnerSpeakerMuted(partnerName: String) = "$partnerName: speaker muted or too quiet"
    fun sessionStopped(reason: String) = "Stopped: $reason"

    // Scene hints
    const val MIRRORED_DIRECTION_HINT = "Each direction is drawn twice: two phones can't tell which side of their line a sound is on."
    const val LAYOUT_NOT_COMPASS_ALIGNED_HINT = "Phone layout from chirp ranging; not aligned to north."
    const val HEARD_NEARBY_HINT = "Sounds show as rings around the phone that heard them."

    // Species list
    const val DRONES_HEADER = "Drones"
    const val BIRDS_HEADER = "Birds"
    const val BIRDS_SUPPORTING = "Tap one to find it above"
    const val NOTHING_HEARD_YET = "Nothing heard yet."
    const val SHOW = "Show"
    const val HIDE = "Hide"
    fun otherSoundsHeader(count: Int) = "Other sounds ($count)"

    // Invite card
    const val INVITE_TITLE = "Invite phones"
    const val INVITE_CODE_INSTRUCTION = "On the other phone: Join, then Enter a code."
    const val NEW_CODE = "New code"
    const val CODE_EXPIRED = "Code expired"
    const val WIFI_JOIN_ADDRESSES_INTRO = "If it doesn't appear, they can open Join → Advanced → Enter address and type:"
    fun wifiSessionVisibleUnderJoin(sessionName: String) = "Others on this Wi-Fi will see '$sessionName' under Join."
    fun codeExpiresIn(minutes: Long, paddedSeconds: String) = "Expires in $minutes:$paddedSeconds"
    fun wrongAttempts(failedAttempts: Int, maximumFailedAttempts: Int) =
        "$failedAttempts of $maximumFailedAttempts wrong ${if (maximumFailedAttempts == 1) "attempt" else "attempts"}"
}
