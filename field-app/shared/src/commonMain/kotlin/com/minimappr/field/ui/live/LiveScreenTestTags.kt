package com.minimappr.field.ui.live

/** Stable test tags for the Live screen's Compose UI tests. */
object LiveScreenTestTags {
    const val SCREEN = "field-live"
    const val HEADER_TITLE = "field-live-header-title"
    const val STOP = "field-live-stop"

    /** Asked after [STOP] while hosting connected phones. */
    const val STOP_QUESTION = "field-live-stop-question"
    const val STOP_CONFIRM = "field-live-stop-confirm"
    const val STOP_CANCEL = "field-live-stop-cancel"

    /** The fixed bar and what it holds besides [HEADER_TITLE], [STOP] and [SETTINGS]. */
    const val STATUS_BAR = "field-live-bar"
    const val PHONE_COUNT = "field-live-phone-count"
    const val INVITE_TOGGLE = "field-live-invite-toggle"

    const val HEADLINE = "field-live-headline"
    const val HEADLINE_EMPTY = "field-live-headline-empty"

    /** In place of [SCENE] until a sound has a position or direction. */
    const val LOCATION_PENDING = "field-live-location-pending"
    const val DETAILS_TOGGLE = "field-live-details-toggle"
    const val PHONES = "field-live-phones"
    const val STATUS_LINE = "field-live-status-line"
    const val PROBLEM_CHIPS = "field-live-problems"
    const val SCENE = "field-live-scene"
    const val SCENE_HINTS = "field-live-scene-hints"
    const val SPECIES_LIST = "field-live-species"
    const val OTHER_SOUNDS_HEADER = "field-live-other-sounds"
    const val OTHER_SOUNDS_TOGGLE = "field-live-other-sounds-toggle"
    const val OTHER_SOUNDS_LIST = "field-live-other-sounds-list"
    const val SHOW_ALL_BIRDS = "field-live-show-all-birds"
    const val SHOW_ALL_DRONES = "field-live-show-all-drones"
    const val SHOW_ALL_GUNSHOTS_EXPLOSIONS = "field-live-show-all-gunshots-explosions"
    const val SHOW_ALL_OTHER_SOUNDS = "field-live-show-all-other-sounds"
    const val INVITE_CARD = "field-live-invite"
    const val INVITE_WIFI_TEXT = "field-live-invite-wifi"
    const val INVITE_CODE = "field-live-invite-code"
    const val INVITE_COUNTDOWN = "field-live-invite-countdown"
    const val INVITE_FAILED_ATTEMPTS = "field-live-invite-failed-attempts"
    const val INVITE_NEW_CODE = "field-live-invite-new-code"

    /** One phone's sync dot in the header ("field-live-phone-<nodeId>"). */
    fun phoneSyncDot(nodeId: UInt): String = "field-live-phone-$nodeId"

    /** One problem chip ("field-live-problem-phone_warm"; per model "field-live-problem-model_missing-yamnet"). */
    fun problemChip(kind: LiveProblemKind, chainMemberId: String? = null): String =
        "field-live-problem-${kind.name.lowercase()}" + (chainMemberId?.let { "-$it" } ?: "")

    /** One status detail row and its tone dot ("field-live-status-clocks", "field-live-status-clocks-dot"). */
    fun statusDetail(kind: LiveStatusDetailKind): String = "field-live-status-${kind.name.lowercase()}"
    fun statusDetailDot(kind: LiveStatusDetailKind): String = statusDetail(kind) + "-dot"

    const val SETTINGS = "field-live-settings"
    const val DRONE_LIST = "field-live-drones"
    const val GUNSHOT_EXPLOSION_LIST = "field-live-gunshots-explosions"
    const val INVITE_WIFI_ADDRESSES = "field-live-invite-wifi-addresses"

    /** One species card by label id ("field-live-species-11173"); an unidentified one by its shape ("field-live-species-unnamed-bird-7"). */
    fun speciesCard(soundKey: LiveSoundKey): String = "field-live-species-${soundKeyTagSuffix(soundKey)}"
    fun regionalMark(soundKey: LiveSoundKey): String = "field-live-regional-mark-${soundKeyTagSuffix(soundKey)}"

    private fun soundKeyTagSuffix(soundKey: LiveSoundKey): String = when (soundKey) {
        is LiveSoundKey.Species -> soundKey.labelId.toString()
        is LiveSoundKey.Unidentified -> when (val shapeId = soundKey.shapeId) {
            null -> "unnamed"
            is LiveShapeId.BirdEntity -> "unnamed-bird-${shapeId.birdEntityId}"
            is LiveShapeId.Call -> "unnamed-call-${shapeId.callId}"
        }
    }
}
