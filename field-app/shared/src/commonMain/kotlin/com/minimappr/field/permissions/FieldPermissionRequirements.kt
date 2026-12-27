package com.minimappr.field.permissions

import com.minimappr.field.session.entry.SessionTransportKind

private const val FIRST_SDK_WITH_NOTIFICATION_PERMISSION = 33
private const val FIRST_SDK_WITH_LOCAL_NETWORK_PERMISSION = 37

/**
 * Whether Android has [permission] as a runtime permission for this app.
 * Local network protection applies only when the app also TARGETS 37: below
 * that INTERNET implies the grant, and Android's guidance is neither to
 * declare nor to request it.
 */
fun runtimePermissionExists(permission: FieldRuntimePermission, deviceSdk: Int, targetSdk: Int): Boolean = when (permission) {
    FieldRuntimePermission.NOTIFICATIONS -> deviceSdk >= FIRST_SDK_WITH_NOTIFICATION_PERMISSION
    FieldRuntimePermission.LOCAL_NETWORK ->
        deviceSdk >= FIRST_SDK_WITH_LOCAL_NETWORK_PERMISSION && targetSdk >= FIRST_SDK_WITH_LOCAL_NETWORK_PERMISSION
    // Runtime permissions on every version this app installs on (31+).
    FieldRuntimePermission.MICROPHONE, FieldRuntimePermission.LOCATION, FieldRuntimePermission.MOTION -> true
}

/**
 * What a run cannot start without, in asking order. [transport] is null for
 * solo and chirp lab. A script launch ([attended] = false) waits for the
 * microphone only: nobody is there to answer, and a missing local network
 * grant shows up as a transport error instead.
 */
fun permissionsRequiredToEnter(transport: SessionTransportKind?, attended: Boolean): List<FieldRuntimePermission> =
    if (attended && transport == SessionTransportKind.LOCAL_WIFI) {
        listOf(FieldRuntimePermission.MICROPHONE, FieldRuntimePermission.LOCAL_NETWORK)
    } else {
        listOf(FieldRuntimePermission.MICROPHONE)
    }

/** Which features are in use, so an optional permission is offered only with the feature that needs it. */
data class FieldPermissionFeatureUse(
    /** The microphone is running (not merely starting). */
    val listening: Boolean,
    /** Hosting or joined: the host uses where the phones are, and their movement matters. */
    val withOtherPhones: Boolean,
    val flagsUnusualBirds: Boolean,
)

/**
 * The one optional permission to offer during a run, or null. Each is
 * offered once: any answer ends it, and Settings keeps the way back. Runs a
 * script started offer nothing.
 */
fun FieldPermissionFlowState.optionalPermissionToOffer(use: FieldPermissionFeatureUse): FieldRuntimePermission? {
    if (!use.listening || !runIsAttended) return null
    val wanted = buildList {
        add(FieldRuntimePermission.NOTIFICATIONS)
        if (use.flagsUnusualBirds || use.withOtherPhones) add(FieldRuntimePermission.LOCATION)
        if (use.withOtherPhones) add(FieldRuntimePermission.MOTION)
    }
    return wanted.firstOrNull { standingOf(it) == FieldPermissionStanding.NOT_ASKED && it !in declinedOffers }
}
