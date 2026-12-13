package com.minimappr.field.ui.settings

/**
 * Reads and edits the shared classifier-chain JSON (session prefs
 * `classifierChainJson`). The real implementation wraps R2's FFI
 * (`parse_field_phone_classifier_chain`, `set_chain_member_enabled`), so the
 * phone and the server agree on what the schema means; Settings never parses
 * the JSON itself. Every edit returns a new whole JSON document.
 */
interface ClassifierChainEditor {
    fun parseMembers(chainJson: String): ClassifierChainParseResult

    /** Flips only [memberId]'s own switch (a chain stage stays effectively off while its parent is off). */
    fun setMemberEnabled(chainJson: String, memberId: String, enabled: Boolean): ClassifierChainEditResult

    /** Sets the field_phone `member_min_confidence` override of [memberId]. */
    fun setMemberMinimumConfidence(chainJson: String, memberId: String, minimumConfidence: Double): ClassifierChainEditResult
}

/**
 * One chain member as Settings needs it. Field meanings follow M1's
 * `FieldPhoneChainMember`: [switchedOn] is the member's own switch, [enabled]
 * also requires the parent of a chain stage to be switched on.
 */
data class ClassifierChainMemberSummary(
    val memberId: String,
    /** The run member this chain stage follows (drone head -> YAMNet); null for a run member. */
    val parentMemberId: String?,
    val switchedOn: Boolean,
    val enabled: Boolean,
    val minimumConfidence: Double,
    /** Wire model id (3 BirdNET, 4 YAMNet, 5 drone head): how a sound category finds the members it needs. */
    val classifierModelId: UShort,
)

sealed interface ClassifierChainParseResult {
    /** Members in chain order: each run member, followed by its chain stages. */
    data class Parsed(val members: List<ClassifierChainMemberSummary>) : ClassifierChainParseResult

    data class Invalid(val detail: String) : ClassifierChainParseResult
}

sealed interface ClassifierChainEditResult {
    data class Edited(val chainJson: String) : ClassifierChainEditResult

    data class Rejected(val detail: String) : ClassifierChainEditResult
}
