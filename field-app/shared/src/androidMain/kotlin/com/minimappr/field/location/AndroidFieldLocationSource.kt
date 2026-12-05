package com.minimappr.field.location

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.location.LocationRequest
import android.os.CancellationSignal
import android.os.SystemClock
import android.util.Log
import com.minimappr.field.FieldLocationConfiguration
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/** Which location permission the user granted; approximate-only must work too. */
enum class FieldLocationPermission { NONE, APPROXIMATE, PRECISE }

fun fieldLocationPermission(context: Context): FieldLocationPermission {
    fun granted(permission: String) = context.checkSelfPermission(permission) == PackageManager.PERMISSION_GRANTED
    return when {
        granted(Manifest.permission.ACCESS_FINE_LOCATION) -> FieldLocationPermission.PRECISE
        granted(Manifest.permission.ACCESS_COARSE_LOCATION) -> FieldLocationPermission.APPROXIMATE
        else -> FieldLocationPermission.NONE
    }
}

/**
 * Platform `LocationManager` (no Play Services): one `getCurrentLocation`
 * at start, then updates while the run is active. The fused provider when
 * the device has one (minSdk 31 guarantees the constant, not the provider);
 * otherwise GPS with precise permission, network with approximate. Fixes
 * arrive on a private thread, never the main or audio threads.
 */
class AndroidFieldLocationSource(
    private val context: Context,
    private val configuration: FieldLocationConfiguration,
    private val onFix: (fix: FieldLocationFix, providerName: String, elapsedRealtimeNowNanoseconds: Long, monotonicNowNanoseconds: Long) -> Unit,
) {
    private val locationManager = context.getSystemService(LocationManager::class.java)
    private var executor: ExecutorService? = null
    private var currentLocationCancellation: CancellationSignal? = null
    private var activeProvider: String? = null
    private val listener = LocationListener { location -> deliver(location) }

    /** False (and nothing started) without location permission or a usable provider. */
    fun start(): Boolean {
        val permission = fieldLocationPermission(context)
        if (permission == FieldLocationPermission.NONE || locationManager == null) return false
        val provider = chooseProvider(permission) ?: return false.also { Log.w(LOG_TAG, "no location provider available") }
        val fixExecutor = Executors.newSingleThreadExecutor { runnable -> Thread(runnable, THREAD_NAME) }
        val quality = if (permission == FieldLocationPermission.PRECISE) LocationRequest.QUALITY_HIGH_ACCURACY else LocationRequest.QUALITY_BALANCED_POWER_ACCURACY
        val request = LocationRequest.Builder(configuration.updateIntervalMilliseconds)
            .setMinUpdateDistanceMeters(configuration.updateMinimumDistanceMeters)
            .setQuality(quality)
            .build()
        val cancellation = CancellationSignal()
        try {
            locationManager.getCurrentLocation(provider, cancellation, fixExecutor) { location -> location?.let(::deliver) }
            locationManager.requestLocationUpdates(provider, request, fixExecutor, listener)
        } catch (revoked: SecurityException) {
            Log.w(LOG_TAG, "location permission revoked: $revoked")
            cancellation.cancel()
            fixExecutor.shutdown()
            return false
        }
        executor = fixExecutor
        currentLocationCancellation = cancellation
        activeProvider = provider
        Log.i(LOG_TAG, "location started: provider=$provider permission=$permission")
        return true
    }

    fun stop() {
        currentLocationCancellation?.cancel()
        currentLocationCancellation = null
        if (activeProvider != null) locationManager?.removeUpdates(listener)
        activeProvider = null
        executor?.shutdown()
        executor = null
    }

    private fun chooseProvider(permission: FieldLocationPermission): String? {
        val manager = locationManager ?: return null
        return when {
            manager.hasProvider(LocationManager.FUSED_PROVIDER) -> LocationManager.FUSED_PROVIDER
            permission == FieldLocationPermission.PRECISE && manager.hasProvider(LocationManager.GPS_PROVIDER) -> LocationManager.GPS_PROVIDER
            manager.hasProvider(LocationManager.NETWORK_PROVIDER) -> LocationManager.NETWORK_PROVIDER
            else -> null
        }
    }

    private fun deliver(location: Location) {
        // Without an accuracy the mesh gate cannot judge the fix, and neither can a user.
        if (!location.hasAccuracy()) return
        val fix = FieldLocationFix(
            latitudeDegrees = location.latitude,
            longitudeDegrees = location.longitude,
            altitudeMeters = if (location.hasAltitude()) location.altitude else null,
            horizontalAccuracyMeters = location.accuracy,
            utcTimeMilliseconds = location.time,
            elapsedRealtimeNanoseconds = location.elapsedRealtimeNanos,
            isApproximate = fieldLocationPermission(context) != FieldLocationPermission.PRECISE,
        )
        onFix(fix, location.provider ?: activeProvider.orEmpty(), SystemClock.elapsedRealtimeNanos(), System.nanoTime())
    }

    private companion object {
        const val LOG_TAG = "FieldLocationSource"
        const val THREAD_NAME = "field-location"
    }
}
