package com.minimappr.field.session.entry

import com.minimappr.field.json.jsonObject

/** dumpsys prefix; the line is `SESSION_ENTRY {json}`. */
const val SESSION_ENTRY_DUMPSYS_PREFIX = "SESSION_ENTRY"

/**
 * `SESSION_ENTRY {json}` body (contract in docs/field_mode_progress/app_usable_t1.md,
 * parsed by scripts/field_app/session_entry_status.py). Every contract key is
 * always present (null when it does not apply) so a script can tell "not
 * hosting on the relay" from "old APK". Keys after `failure_reason` are
 * additive extras.
 */
fun SessionEntryState.toSessionEntryJson(): String = jsonObject {
    val joinCode = (this@toSessionEntryJson as? SessionEntryState.HostingCellular)?.joinCode
    put("transport", transport?.wireName)
    put("state", wireName)
    put("join_code", joinCode?.displayText)
    put("join_code_expires_at_unix_ms", joinCode?.expiresAtUnixMs)
    put("member_count", hostMemberCount())
    put("failed_attempts", joinCode?.failedAttempts)
    put("maximum_failed_attempts", joinCode?.maximumFailedAttempts)
    put("relay_connected", relayConnected())
    put("failure_reason", (this@toSessionEntryJson as? SessionEntryState.Failed)?.reason?.wireName)
    put("failure_detail", (this@toSessionEntryJson as? SessionEntryState.Failed)?.reason?.detailOrNull())
    put("preparing_step", (this@toSessionEntryJson as? SessionEntryState.Preparing)?.step?.wireName)
    put("host_display_name", (this@toSessionEntryJson as? SessionEntryState.Joined)?.hostDisplayName)
    val joinAddresses = (this@toSessionEntryJson as? SessionEntryState.HostingWifi)?.joinAddresses
    if (joinAddresses == null) put("join_addresses", null as String?) else putStrings("join_addresses", joinAddresses)
}

fun SessionEntryState.toSessionEntryDumpsysLine(): String = "$SESSION_ENTRY_DUMPSYS_PREFIX ${toSessionEntryJson()}"

/** The host's view only (the contract: host included); a joiner does not know the full membership. */
private fun SessionEntryState.hostMemberCount(): Int? = when (this) {
    is SessionEntryState.HostingWifi -> memberCount
    is SessionEntryState.HostingCellular -> memberCount
    else -> null
}

/** Only the relay host tracks a relay link here; a relay joiner reports it through SYNC_STATUS. */
private fun SessionEntryState.relayConnected(): Boolean? = (this as? SessionEntryState.HostingCellular)?.relayConnected

private fun SessionEntryFailure.detailOrNull(): String? = when (this) {
    is SessionEntryFailure.RelayUnreachable -> detail
    is SessionEntryFailure.HostUnreachable -> detail
    is SessionEntryFailure.NoHostAtAddress -> hostAndPort
    is SessionEntryFailure.AudioStartFailed -> detail
    is SessionEntryFailure.Unexpected -> detail
    is SessionEntryFailure.PermissionDenied -> permission.wireName
    is SessionEntryFailure.WrongJoinCode -> remainingAttempts?.let { "remaining_attempts=$it" }
    else -> null
}
