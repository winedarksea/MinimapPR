package com.minimappr.field.session.entry

import com.minimappr.field.ui.settings.FieldSettingsSessionAuthority
import kotlinx.coroutines.flow.StateFlow

/**
 * The platform's session-entry service as the shared UI sees it: the
 * Start / Join / Host screens read these flows and call [SessionEntryActions].
 * The Android shell (FieldMainActivity + the foreground service) implements
 * it; the UI never touches transports, NSD or the settings store directly.
 */
interface SessionEntryCoordinator : SessionEntryActions {
    val state: StateFlow<SessionEntryState>

    /** Wi-Fi sessions on this network (NSD); cloud sessions never appear here. */
    val discoveredSessions: StateFlow<List<DiscoveredSession>>

    /** Pre-flight per hosting choice (Wi-Fi present; internet + relay health for cellular). */
    val hostingReadiness: StateFlow<HostingReadinessByChoice>

    /** Who owns session-wide settings right now: this phone, or the host of the session it joined. */
    val settingsAuthority: StateFlow<FieldSettingsSessionAuthority>
}
