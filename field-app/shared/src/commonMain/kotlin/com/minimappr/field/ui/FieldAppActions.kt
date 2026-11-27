package com.minimappr.field.ui

import com.minimappr.field.chirplab.ChirpLabRole
import com.minimappr.field.session.DiscoveredFieldHost

/** Everything the shared UI can ask the platform shell to do. */
class FieldAppActions(
    /** Listen solo: capture → Stage-1 → classifier with no partner (CAPTURE mode). */
    val onStartCapture: () -> Unit = {},
    val onStopService: () -> Unit = {},
    val onStartChirpLab: (ChirpLabRole) -> Unit = {},
    val onHostSession: () -> Unit = {},
    val onJoinDiscoveredHost: (DiscoveredFieldHost) -> Unit = {},
    val onJoinTypedAddress: (String) -> Unit = {},
    val onRequestPermissions: () -> Unit = {},
    /** Home name field edits; the shell caps, saves and echoes back the value. */
    val onPhoneNameChanged: (String) -> Unit = {},
)
