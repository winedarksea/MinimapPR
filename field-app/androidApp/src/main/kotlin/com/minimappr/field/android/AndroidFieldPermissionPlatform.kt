package com.minimappr.field.android

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.provider.Settings
import androidx.core.content.edit
import com.minimappr.field.permissions.FieldPermissionMemory
import com.minimappr.field.permissions.FieldPermissionPlatform
import com.minimappr.field.permissions.FieldPermissionReading
import com.minimappr.field.permissions.FieldRuntimePermission
import com.minimappr.field.permissions.runtimePermissionExists

private const val MEMORY_PREFERENCES_NAME = "field_permission_memory"
private const val REFUSED_BEFORE_KEY_SUFFIX = ".refused_before"
private const val EXPLAINING_SUGGESTED_KEY_SUFFIX = ".explaining_suggested"
private const val OFFER_DECLINED_KEY_SUFFIX = ".offer_declined"

/** Android 17 local-network permission; a string because compileSdk 36 has no constant. */
private const val ACCESS_LOCAL_NETWORK_PERMISSION = "android.permission.ACCESS_LOCAL_NETWORK"

/** Location asks for both, so Android's dialog offers "approximate"; either one counts as granted. */
internal val FieldRuntimePermission.androidNames: List<String>
    get() = when (this) {
        FieldRuntimePermission.MICROPHONE -> listOf(Manifest.permission.RECORD_AUDIO)
        FieldRuntimePermission.NOTIFICATIONS -> listOf(Manifest.permission.POST_NOTIFICATIONS)
        FieldRuntimePermission.LOCATION -> listOf(Manifest.permission.ACCESS_FINE_LOCATION, Manifest.permission.ACCESS_COARSE_LOCATION)
        FieldRuntimePermission.LOCAL_NETWORK -> listOf(ACCESS_LOCAL_NETWORK_PERMISSION)
        FieldRuntimePermission.MOTION -> listOf(Manifest.permission.ACTIVITY_RECOGNITION)
    }

/** `RequestMultiplePermissions` result → [com.minimappr.field.permissions.FieldPermissionFlow.onSystemAnswer]. */
internal fun fieldPermissionAnswers(androidAnswers: Map<String, Boolean>): Map<FieldRuntimePermission, Boolean> =
    FieldRuntimePermission.entries.mapNotNull { permission ->
        val answers = permission.androidNames.mapNotNull(androidAnswers::get)
        if (answers.isEmpty()) null else permission to answers.any { it }
    }.toMap()

/** Android's side of the permission flow: reads, remembers, asks and opens settings; every decision is in the flow. */
internal class AndroidFieldPermissionPlatform(
    private val activity: Activity,
    private val launchSystemDialog: (Array<String>) -> Unit,
) : FieldPermissionPlatform {
    private val memoryPreferences = activity.applicationContext.getSharedPreferences(MEMORY_PREFERENCES_NAME, Context.MODE_PRIVATE)

    override fun read(permission: FieldRuntimePermission) = FieldPermissionReading(
        existsOnThisAndroid = runtimePermissionExists(permission, Build.VERSION.SDK_INT, activity.applicationInfo.targetSdkVersion),
        granted = permission.androidNames.any { activity.checkSelfPermission(it) == PackageManager.PERMISSION_GRANTED },
        androidSuggestsExplaining = permission.androidNames.any(activity::shouldShowRequestPermissionRationale),
    )

    override fun loadMemory(permission: FieldRuntimePermission) = FieldPermissionMemory(
        refusedBefore = memoryPreferences.getBoolean(permission.wireName + REFUSED_BEFORE_KEY_SUFFIX, false),
        androidOnceSuggestedExplaining = memoryPreferences.getBoolean(permission.wireName + EXPLAINING_SUGGESTED_KEY_SUFFIX, false),
        offerDeclined = memoryPreferences.getBoolean(permission.wireName + OFFER_DECLINED_KEY_SUFFIX, false),
    )

    override fun saveMemory(permission: FieldRuntimePermission, memory: FieldPermissionMemory) = memoryPreferences.edit {
        putBoolean(permission.wireName + REFUSED_BEFORE_KEY_SUFFIX, memory.refusedBefore)
        putBoolean(permission.wireName + EXPLAINING_SUGGESTED_KEY_SUFFIX, memory.androidOnceSuggestedExplaining)
        putBoolean(permission.wireName + OFFER_DECLINED_KEY_SUFFIX, memory.offerDeclined)
    }

    override fun showSystemDialog(permission: FieldRuntimePermission) = launchSystemDialog(permission.androidNames.toTypedArray())

    override fun openSystemSettings(permission: FieldRuntimePermission) {
        val intent = if (permission == FieldRuntimePermission.NOTIFICATIONS) {
            Intent(Settings.ACTION_APP_NOTIFICATION_SETTINGS).putExtra(Settings.EXTRA_APP_PACKAGE, activity.packageName)
        } else {
            Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", activity.packageName, null))
        }
        activity.startActivity(intent)
    }
}
