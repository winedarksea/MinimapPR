package com.minimappr.field.ui.start

import com.minimappr.field.models.FieldModelMemberIds

/**
 * Start-flow constants. The join-code shape mirrors
 * `minimappr-transport/src/join_code.rs` (JOIN_CODE_LOOKUP_LENGTH,
 * JOIN_CODE_SECRET_DIGIT_COUNT); it only drives as-you-type display, the FFI
 * parser stays the judge of validity.
 */
data class StartFlowConfiguration(
    val joinCodeLookupLength: Int = 4,
    val joinCodeSecretDigitCount: Int = 6,
    val joinCodeSeparator: Char = '-',
    /** Example code shown in the code field's placeholder. */
    val joinCodeExample: String = "K7QX-731904",
    /** Example address shown in the Advanced address field's placeholder. */
    val joinAddressExample: String = "192.168.1.20:47480",
    /** How the Start banner names a chain member's model; members not listed use the manifest display name. */
    val bannerModelNounsByMemberId: Map<String, String> = mapOf(
        FieldModelMemberIds.BIRDNET to "Bird model",
        FieldModelMemberIds.YAMNET to "Drone detection model",
        FieldModelMemberIds.DRONE_HEAD to "Drone detection model",
    ),
) {
    val joinCodeCompactLength: Int get() = joinCodeLookupLength + joinCodeSecretDigitCount
}
