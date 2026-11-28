package com.minimappr.field.session.entry

/** The host's current relay join code as the Invite card shows it. */
data class HostJoinCodeDisplay(
    /** `K7QX-731904` (FFI `FieldHostJoinCode.display_text`). */
    val displayText: String,
    val expiresAtUnixMs: Long,
    val failedAttempts: Int,
    val maximumFailedAttempts: Int,
) {
    /** The relay refuses this code once the host has counted the maximum wrong attempts. */
    val isExhausted: Boolean get() = failedAttempts >= maximumFailedAttempts

    fun isExpired(nowUnixMs: Long): Boolean = nowUnixMs >= expiresAtUnixMs

    fun remainingMilliseconds(nowUnixMs: Long): Long = (expiresAtUnixMs - nowUnixMs).coerceAtLeast(0)
}
