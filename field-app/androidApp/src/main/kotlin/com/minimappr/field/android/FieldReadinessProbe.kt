package com.minimappr.field.android

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import com.minimappr.field.FieldAppConfiguration
import com.minimappr.field.classify.BirdnetV3OnnxClassifier
import com.minimappr.field.classify.FieldClassifierAvailability
import com.minimappr.field.classify.wireName
import com.minimappr.field.session.lanJoinAddresses
import com.minimappr.field.ui.FieldReadiness

/**
 * Builds the Home readiness card. Cheap enough to poll every couple of
 * seconds: permission checks, two file stats (no model load), the active
 * network's transports and the interface list.
 */
class FieldReadinessProbe(private val context: Context, private val configuration: FieldAppConfiguration) {
    fun probe(localNetworkPermission: String?): FieldReadiness {
        val availability = BirdnetV3OnnxClassifier.forApplicationModelDirectory(context, configuration.classifier).currentAvailability()
        return FieldReadiness(
            recordAudioGranted = isGranted(Manifest.permission.RECORD_AUDIO),
            notificationsGranted = isGranted(Manifest.permission.POST_NOTIFICATIONS),
            localNetworkGranted = localNetworkPermission?.let(::isGranted),
            classifierModelState = availability.wireName,
            classifierModelPresent = availability !is FieldClassifierAvailability.ModelMissing,
            classifierModelDirectory = BirdnetV3OnnxClassifier.modelDirectory(context, configuration.classifier).absolutePath,
            wifiConnected = wifiConnected(),
            joinAddresses = lanJoinAddresses(configuration.session.hostListenPort),
        )
    }

    private fun isGranted(permission: String) = context.checkSelfPermission(permission) == PackageManager.PERMISSION_GRANTED

    private fun wifiConnected(): Boolean {
        val connectivity = context.getSystemService(ConnectivityManager::class.java)
        val capabilities = connectivity.getNetworkCapabilities(connectivity.activeNetwork) ?: return false
        return capabilities.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)
    }
}
