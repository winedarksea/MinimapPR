package com.minimappr.field.permissions

import com.minimappr.field.node.FieldServiceMode

/** Android foreground service types Field uses (mapped to `ServiceInfo` constants by the shell). */
enum class FieldForegroundServiceType { MICROPHONE, MEDIA_PLAYBACK, LOCATION }

/** Location only when granted: Android 14+ refuses startForeground for a type whose permission is missing. */
fun foregroundServiceTypesFor(mode: FieldServiceMode, locationGranted: Boolean): Set<FieldForegroundServiceType> = buildSet {
    add(FieldForegroundServiceType.MICROPHONE)
    if (mode != FieldServiceMode.CAPTURE) add(FieldForegroundServiceType.MEDIA_PLAYBACK)
    if (locationGranted && mode != FieldServiceMode.CHIRP_LAB) add(FieldForegroundServiceType.LOCATION)
}

/** The types to promote a running service to, or null when it already holds everything it can use. Never drops a type. */
fun foregroundServiceTypesToAdopt(
    current: Set<FieldForegroundServiceType>,
    mode: FieldServiceMode,
    locationGranted: Boolean,
): Set<FieldForegroundServiceType>? = (current + foregroundServiceTypesFor(mode, locationGranted)).takeIf { it != current }
