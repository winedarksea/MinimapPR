package com.minimappr.field.location

/**
 * One platform location fix. [elapsedRealtimeNanoseconds] is the fix time on
 * BOOTTIME (Android `Location.getElapsedRealtimeNanos`); [isApproximate] is
 * true when only coarse permission was granted (the OS then obfuscates the
 * position to ~2 km).
 */
data class FieldLocationFix(
    val latitudeDegrees: Double,
    val longitudeDegrees: Double,
    val altitudeMeters: Double?,
    val horizontalAccuracyMeters: Float,
    val utcTimeMilliseconds: Long,
    val elapsedRealtimeNanoseconds: Long,
    val isApproximate: Boolean,
) {
    fun toStored() = FieldStoredLocationFix(latitudeDegrees, longitudeDegrees, horizontalAccuracyMeters, utcTimeMilliseconds, isApproximate)
}

/**
 * The last fix, persisted in device preferences so the regional check works
 * at the next start before (or without) a fresh fix. Wall-clock time only:
 * BOOTTIME means nothing after a reboot.
 */
data class FieldStoredLocationFix(
    val latitudeDegrees: Double,
    val longitudeDegrees: Double,
    val horizontalAccuracyMeters: Float,
    val utcTimeMilliseconds: Long,
    val isApproximate: Boolean,
)

/**
 * A BOOTTIME fix time onto CLOCK_MONOTONIC (what capture anchors use).
 * The two clocks differ only by time spent suspended, read now from both;
 * a fix taken before a suspend maps slightly early, which a still phone's
 * layout anchor does not notice.
 */
fun bootTimeToMonotonicNanoseconds(fixElapsedRealtimeNanoseconds: Long, elapsedRealtimeNowNanoseconds: Long, monotonicNowNanoseconds: Long): Long =
    fixElapsedRealtimeNanoseconds - (elapsedRealtimeNowNanoseconds - monotonicNowNanoseconds)

/** Only precise, accurate fixes may anchor the mesh layout; every fix still feeds the regional check. */
fun FieldLocationFix.qualifiesForMeshLayout(maximumHorizontalAccuracyMeters: Float): Boolean =
    !isApproximate && horizontalAccuracyMeters <= maximumHorizontalAccuracyMeters
