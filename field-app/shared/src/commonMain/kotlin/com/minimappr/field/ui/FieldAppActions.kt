package com.minimappr.field.ui

import com.minimappr.field.chirplab.ChirpLabRole
import com.minimappr.field.session.DiscoveredFieldHost
import com.minimappr.field.session.entry.SessionEntryRequest

/** Everything the shared UI can ask the platform shell to do. */
class FieldAppActions(
    /** Listen solo: capture → Stage-1 → classifier with no partner (CAPTURE mode). */
    val onStartCapture: () -> Unit = {},
    val onStopService: () -> Unit = {},
    val onStartChirpLab: (ChirpLabRole) -> Unit = {},
    // Legacy home flow (FieldApp without services); the services flow goes through SessionEntryCoordinator.
    val onHostSession: () -> Unit = {},
    val onJoinDiscoveredHost: (DiscoveredFieldHost) -> Unit = {},
    val onJoinTypedAddress: (String) -> Unit = {},
    val onRequestPermissions: () -> Unit = {},
    /** Home name field edits; the shell caps, saves and echoes back the value. */
    val onPhoneNameChanged: (String) -> Unit = {},
    /**
     * Start flow: a Join / Host / Solo choice was tapped. The shell asks for
     * the runtime permissions [request] needs (microphone, notifications,
     * local network for Wi-Fi) and calls `proceed` once they are granted, so
     * nothing is asked up front. It never calls `proceed` when the
     * microphone is refused. The default proceeds straight away, for a shell
     * whose `SessionEntryCoordinator.start` requests permissions itself
     * (`SessionEntryPreparationStep.REQUESTING_PERMISSIONS`).
     */
    val onEnsurePermissionsForSessionEntry: (request: SessionEntryRequest, proceed: () -> Unit) -> Unit = { _, proceed -> proceed() },
) {
    /** Same actions with Stop replaced (the services flow also cancels the session entry). */
    fun withStopService(onStop: () -> Unit): FieldAppActions = FieldAppActions(
        onStartCapture = onStartCapture,
        onStopService = onStop,
        onStartChirpLab = onStartChirpLab,
        onHostSession = onHostSession,
        onJoinDiscoveredHost = onJoinDiscoveredHost,
        onJoinTypedAddress = onJoinTypedAddress,
        onRequestPermissions = onRequestPermissions,
        onPhoneNameChanged = onPhoneNameChanged,
        onEnsurePermissionsForSessionEntry = onEnsurePermissionsForSessionEntry,
    )
}
