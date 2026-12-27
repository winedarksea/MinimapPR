package com.minimappr.field.location

import com.minimappr.field.FieldLocationConfiguration
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

/** What the run knows about this phone's position, for dumpsys and the regional check. */
data class FieldLocationStatus(
    /** "none", "stored" (last run's fix) or the live provider name. */
    val source: String,
    /** The newest fix: live, else the stored one; null when neither exists. */
    val latestFix: FieldStoredLocationFix?,
    /** Whether the newest live fix passed the accuracy gate and the device accepted it. */
    val forwardedToMesh: Boolean,
    /** False when location permission was denied: the run continues without it. */
    val permissionGranted: Boolean,
) {
    companion object {
        const val SOURCE_NONE = "none"
        const val SOURCE_STORED = "stored"
    }
}

/**
 * Per-run location state: gates each live fix for the mesh, persists it for
 * the next start, and publishes [status]. Platform-free so the gate and the
 * clock conversion are unit-tested; the Android source only delivers fixes.
 */
class FieldSessionLocationTracker(
    private val configuration: FieldLocationConfiguration,
    storedFix: FieldStoredLocationFix?,
    permissionGranted: Boolean,
    private val persistFix: (FieldStoredLocationFix) -> Unit,
    /** Sends a qualifying fix to the device; false when the device refused it (no capture anchor or session clock yet). */
    private val forwardToMesh: (fix: FieldLocationFix, fixMonotonicNanoseconds: Long) -> Boolean,
) {
    private val mutableStatus = MutableStateFlow(
        FieldLocationStatus(
            source = if (storedFix == null) FieldLocationStatus.SOURCE_NONE else FieldLocationStatus.SOURCE_STORED,
            latestFix = storedFix,
            forwardedToMesh = false,
            permissionGranted = permissionGranted,
        ),
    )
    val status: StateFlow<FieldLocationStatus> = mutableStatus.asStateFlow()

    /** Location was allowed while the run was already going. */
    fun onPermissionGranted() = mutableStatus.update { it.copy(permissionGranted = true) }

    /** Called on the provider's executor with the clocks read alongside the fix. */
    fun onFix(fix: FieldLocationFix, providerName: String, elapsedRealtimeNowNanoseconds: Long, monotonicNowNanoseconds: Long) {
        val forwarded = fix.qualifiesForMeshLayout(configuration.meshGnssMaximumHorizontalAccuracyMeters) &&
            forwardToMesh(fix, bootTimeToMonotonicNanoseconds(fix.elapsedRealtimeNanoseconds, elapsedRealtimeNowNanoseconds, monotonicNowNanoseconds))
        val stored = fix.toStored()
        mutableStatus.update { it.copy(source = providerName, latestFix = stored, forwardedToMesh = forwarded) }
        persistFix(stored)
    }
}
