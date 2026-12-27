package com.minimappr.field.ui.permissions

import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.permissions.FieldPermissionStanding
import com.minimappr.field.permissions.FieldRuntimePermission
import com.minimappr.field.ui.WI_FI

/** What a permission is for, in the words shown before Android's own dialog. */
object FieldPermissionText {
    const val CONTINUE = "Continue"
    const val TRY_AGAIN = "Try again"
    const val OPEN_ANDROID_SETTINGS = "Open Android settings"
    const val ALLOW = "Allow"
    const val NOT_NOW = "Not now"
    const val SETTINGS_SECTION = "Permissions"
    const val ALLOWED = "Allowed"
    const val NOT_ALLOWED = "Not allowed"
    const val NOT_ASKED = "Not asked yet"

    fun name(permission: FieldRuntimePermission): String = when (permission) {
        FieldRuntimePermission.MICROPHONE -> "Microphone"
        FieldRuntimePermission.NOTIFICATIONS -> "Notifications"
        FieldRuntimePermission.LOCATION -> "Location"
        FieldRuntimePermission.LOCAL_NETWORK -> "Local network"
        FieldRuntimePermission.MOTION -> "Physical activity"
    }

    /** [reportedSounds]: what the run, or the next one, reports; only some kinds raise an alert. */
    fun purpose(permission: FieldRuntimePermission, reportedSounds: Set<FieldReportableSoundCategory> = emptySet()): String = when (permission) {
        FieldRuntimePermission.MICROPHONE ->
            "Field listens through the microphone to name the sounds around you. When you listen solo, the sound stays on this phone."
        FieldRuntimePermission.NOTIFICATIONS ->
            "Shows the latest sound${alertsText(reportedSounds)} and a Stop button while the screen is off. Listening works without it."
        FieldRuntimePermission.LOCATION ->
            "Marks birds that are unusual where you are. In a session, the host also gets this phone's position and works out where the group is. " +
                "Approximate is enough to mark birds. Listening works without it."
        FieldRuntimePermission.LOCAL_NETWORK -> "Needed to find and reach the other phones of a $WI_FI session."
        FieldRuntimePermission.MOTION ->
            "Lets a session tell walking from handling the phone, so it knows when a phone has moved. The session works without it."
    }

    private fun alertsText(reportedSounds: Set<FieldReportableSoundCategory>): String {
        val alerting = listOf(FieldReportableSoundCategory.DRONE to "drones", FieldReportableSoundCategory.GUNSHOT_EXPLOSION to "gunshots")
            .filter { (category, _) -> category in reportedSounds }.map { (_, name) -> name }
        return if (alerting.isEmpty()) "" else ", alerts for ${alerting.joinToString(" and ")},"
    }

    /** Title of the screen a waiting start shows. */
    fun entryTitle(permission: FieldRuntimePermission, standing: FieldPermissionStanding): String =
        if (standing == FieldPermissionStanding.NOT_ASKED) "${name(permission)} needed" else "${name(permission)} not allowed"

    /** What the user can do about [standing]; null when the purpose and the button say it all. */
    fun wayForward(permission: FieldRuntimePermission, standing: FieldPermissionStanding): String? = when (standing) {
        FieldPermissionStanding.NOT_ASKED -> "Android asks you next."
        FieldPermissionStanding.REFUSED_CAN_ASK_AGAIN -> "Without it this can't start. You can try again."
        FieldPermissionStanding.REFUSED_MAYBE_FOR_GOOD ->
            "Without it this can't start. Try again, or if Android doesn't ask, allow \"${name(permission)}\" in Android settings and come back."
        FieldPermissionStanding.REFUSED_FOR_GOOD ->
            "Android won't ask again. Allow \"${name(permission)}\" in Android settings, then come back here."
        FieldPermissionStanding.GRANTED, FieldPermissionStanding.NOT_NEEDED_ON_THIS_ANDROID -> null
    }

    fun standingLabel(standing: FieldPermissionStanding): String = when (standing) {
        FieldPermissionStanding.GRANTED, FieldPermissionStanding.NOT_NEEDED_ON_THIS_ANDROID -> ALLOWED
        FieldPermissionStanding.NOT_ASKED -> NOT_ASKED
        FieldPermissionStanding.REFUSED_CAN_ASK_AGAIN,
        FieldPermissionStanding.REFUSED_MAYBE_FOR_GOOD,
        FieldPermissionStanding.REFUSED_FOR_GOOD,
        -> NOT_ALLOWED
    }
}

/** Stable tags for the device tests. */
object FieldPermissionTestTags {
    const val ENTRY_SCREEN = "field-permission-entry"
    const val ENTRY_EXPLANATION = "field-permission-entry-explanation"
    const val ENTRY_ASK = "field-permission-entry-ask"
    const val ENTRY_OPEN_SETTINGS = "field-permission-entry-open-settings"
    const val ENTRY_BACK = "field-permission-entry-back"
    const val SETTINGS_SECTION = "field-permission-settings"

    fun card(permission: FieldRuntimePermission) = "field-permission-card-${permission.wireName}"
    fun cardAllow(permission: FieldRuntimePermission) = "field-permission-card-${permission.wireName}-allow"
    fun cardNotNow(permission: FieldRuntimePermission) = "field-permission-card-${permission.wireName}-not-now"
    fun cardOpenSettings(permission: FieldRuntimePermission) = "field-permission-card-${permission.wireName}-open-settings"
    fun settingsOpenSettings(permission: FieldRuntimePermission) = "field-permission-settings-${permission.wireName}-open-settings"
    fun settingsAction(permission: FieldRuntimePermission) = "field-permission-settings-${permission.wireName}"
}
