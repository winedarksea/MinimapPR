package com.minimappr.field.ui.components

import com.minimappr.field.ui.theme.FieldStatusTone

/**
 * Default test tags of the shared components. Every component also takes a
 * `testTag` parameter: screens pass their own stable tag (e.g.
 * "start-choice-host") when a test must find one specific instance; the
 * defaults below only identify the component kind.
 */
object FieldComponentTestTags {
    const val CARD = "field-card"
    const val STATUS_CHIP = "field-status-chip"
    const val SECTION_HEADER = "field-section-header"
    const val SECTION_HEADER_ACTION = "field-section-header-action"
    const val EMPTY_STATE = "field-empty-state"
    const val EMPTY_STATE_ACTION = "field-empty-state-action"
    const val CHOICE_CARD = "field-choice-card"
    const val SYNC_DOT = "field-sync-dot"
    const val BANNER = "field-banner"
    const val BANNER_ACTION = "field-banner-action"

    /**
     * Tag of the tone marker inside a chip, banner or sync dot
     * ("<componentTag>-tone-ok"), so a UI test can assert a tone without
     * comparing colours.
     */
    fun toneMarkerTag(componentTag: String, tone: FieldStatusTone): String =
        "$componentTag-tone-${tone.name.lowercase()}"
}
