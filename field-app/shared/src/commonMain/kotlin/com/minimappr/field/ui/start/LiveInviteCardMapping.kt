package com.minimappr.field.ui.start

import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.ui.live.LiveInviteCardState

/**
 * The Live screen's Invite card for the host. [advertisedPhoneName] is the
 * name the Wi-Fi advertisement carries (the saved phone name), so the card
 * tells the host exactly which row joiners will see. Joiners, solo and
 * anything not hosting get no card.
 */
fun SessionEntryState.liveInviteCard(advertisedPhoneName: String): LiveInviteCardState? = when (this) {
    is SessionEntryState.HostingWifi -> LiveInviteCardState.WifiSession(advertisedSessionName = advertisedPhoneName, joinAddresses = joinAddresses)
    is SessionEntryState.HostingCellular -> LiveInviteCardState.CellularJoinCode(
        displayCode = joinCode.displayText,
        expiresAtUnixMs = joinCode.expiresAtUnixMs,
        failedAttempts = joinCode.failedAttempts,
        maximumFailedAttempts = joinCode.maximumFailedAttempts,
    )
    SessionEntryState.Idle, is SessionEntryState.Preparing, is SessionEntryState.Joined, is SessionEntryState.Failed -> null
}
