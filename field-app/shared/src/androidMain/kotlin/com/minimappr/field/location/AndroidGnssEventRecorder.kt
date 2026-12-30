package com.minimappr.field.location

import android.annotation.SuppressLint
import android.content.Context
import android.location.GnssStatus
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.location.LocationRequest
import android.os.SystemClock
import android.util.Log
import com.minimappr.field.recording.FieldRunEventLog
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

private const val LOG_TAG = "FieldGnssRecorder"
private const val THREAD_NAME = "field-gnss-record"
/** Queued fixes take microseconds; the bound only keeps a stuck thread from holding up Stop. */
private const val DRAIN_TIMEOUT_MILLISECONDS = 500L

/**
 * Logs the satellite receiver's own fixes into a run recording. Separate from the session's location source
 * (which may be the fused provider and feeds the mesh): a recording must say what the receiver measured.
 * Callbacks run on a private thread and [eventLog] never blocks, so audio threads are not involved.
 */
class AndroidGnssEventRecorder(
    private val context: Context,
    private val intervalMilliseconds: Long,
    private val eventLog: FieldRunEventLog,
) {
    private val locationManager = context.getSystemService(LocationManager::class.java)
    private var executor: ExecutorService? = null
    private var reportedUnavailableReason: String? = null
    @Volatile private var satellites: GnssSatelliteCounts? = null
    @Volatile private var fixCount = 0

    private val listener = LocationListener { location -> record(location) }
    private val statusCallback = object : GnssStatus.Callback() {
        override fun onSatelliteStatusChanged(status: GnssStatus) {
            satellites = GnssSatelliteCounts((0 until status.satelliteCount).count(status::usedInFix), status.satelliteCount)
        }
    }

    /** Idempotent: call again when a permission is granted during the run. */
    @SuppressLint("MissingPermission")
    @Synchronized
    fun start() {
        if (executor != null) return
        val manager = locationManager
        if (manager == null || !manager.hasProvider(LocationManager.GPS_PROVIDER)) return unavailable("this phone has no GPS provider")
        if (fieldLocationPermission(context) != FieldLocationPermission.PRECISE) return unavailable("precise location not granted")
        val callbacks = Executors.newSingleThreadExecutor { runnable -> Thread(runnable, THREAD_NAME) }
        val request = LocationRequest.Builder(intervalMilliseconds)
            .setMinUpdateDistanceMeters(0f)
            .setQuality(LocationRequest.QUALITY_HIGH_ACCURACY)
            .build()
        try {
            manager.requestLocationUpdates(LocationManager.GPS_PROVIDER, request, callbacks, listener)
            manager.registerGnssStatusCallback(callbacks, statusCallback)
        } catch (revoked: SecurityException) {
            Log.w(LOG_TAG, "location permission revoked: $revoked")
            manager.removeUpdates(listener)
            callbacks.shutdown()
            return unavailable("location permission revoked")
        }
        executor = callbacks
        val switchedOff = if (manager.isProviderEnabled(LocationManager.GPS_PROVIDER)) null else "location is switched off"
        eventLog.appendGnssState(GnssRecordingState.LISTENING, switchedOff, LocationManager.GPS_PROVIDER, fixCount, satellites)
    }

    /** Before the recording closes: the last line says how many fixes it holds. */
    @Synchronized
    fun stop() {
        val callbacks = executor ?: return
        executor = null
        locationManager?.removeUpdates(listener)
        locationManager?.unregisterGnssStatusCallback(statusCallback)
        // Behind the fixes still queued, so that none of them is lost or logged after the count.
        callbacks.execute {
            eventLog.appendGnssState(GnssRecordingState.STOPPED, null, LocationManager.GPS_PROVIDER, fixCount, satellites)
        }
        callbacks.shutdown()
        if (!callbacks.awaitTermination(DRAIN_TIMEOUT_MILLISECONDS, TimeUnit.MILLISECONDS)) Log.w(LOG_TAG, "fixes still queued at stop")
    }

    private fun unavailable(reason: String) {
        if (reason == reportedUnavailableReason) return
        reportedUnavailableReason = reason
        Log.i(LOG_TAG, "no GNSS recording: $reason")
        eventLog.appendGnssState(GnssRecordingState.UNAVAILABLE, reason, LocationManager.GPS_PROVIDER, fixCount, null)
    }

    private fun record(location: Location) {
        fixCount += 1
        eventLog.appendGnssFix(
            GnssFixRecord(
                latitudeDegrees = location.latitude,
                longitudeDegrees = location.longitude,
                altitudeMeters = if (location.hasAltitude()) location.altitude else null,
                horizontalAccuracyMeters = if (location.hasAccuracy()) location.accuracy.toDouble() else null,
                verticalAccuracyMeters = if (location.hasVerticalAccuracy()) location.verticalAccuracyMeters.toDouble() else null,
                utcMilliseconds = location.time,
                elapsedRealtimeNanoseconds = location.elapsedRealtimeNanos,
                elapsedRealtimeNowNanoseconds = SystemClock.elapsedRealtimeNanos(),
                provider = location.provider ?: LocationManager.GPS_PROVIDER,
                satellites = satellites,
            ),
        )
    }
}
