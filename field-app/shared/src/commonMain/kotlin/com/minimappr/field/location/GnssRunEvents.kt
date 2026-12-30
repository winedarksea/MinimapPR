package com.minimappr.field.location

import com.minimappr.field.recording.FieldRunEventLog
import com.minimappr.field.recording.FieldRunEventTypes

/** One receiver fix as logged in a run's events.jsonl; what the platform did not report stays null. */
data class GnssFixRecord(
    val latitudeDegrees: Double,
    val longitudeDegrees: Double,
    val altitudeMeters: Double?,
    val horizontalAccuracyMeters: Double?,
    val verticalAccuracyMeters: Double?,
    val utcMilliseconds: Long,
    /** The fix's time on the elapsed-realtime clock. */
    val elapsedRealtimeNanoseconds: Long,
    /**
     * The same clock when the line was written. With `t_ns` it ties the fix to the capture timeline: `t_ns`
     * stands still while the phone sleeps and this clock does not, so the pair must come from the same line.
     */
    val elapsedRealtimeNowNanoseconds: Long,
    val provider: String,
    val satellites: GnssSatelliteCounts?,
)

data class GnssSatelliteCounts(val usedInFix: Int, val inView: Int)

/** Why a run does or does not hold fixes. */
enum class GnssRecordingState(val wireName: String) {
    LISTENING("listening"),
    UNAVAILABLE("unavailable"),
    STOPPED("stopped"),
}

fun FieldRunEventLog.appendGnssFix(fix: GnssFixRecord) = append(FieldRunEventTypes.GNSS_FIX) {
    put("latitude_deg", fix.latitudeDegrees)
    put("longitude_deg", fix.longitudeDegrees)
    put("altitude_m", fix.altitudeMeters)
    put("horizontal_accuracy_m", fix.horizontalAccuracyMeters)
    put("vertical_accuracy_m", fix.verticalAccuracyMeters)
    put("utc_ms", fix.utcMilliseconds)
    put("elapsed_realtime_ns", fix.elapsedRealtimeNanoseconds)
    put("elapsed_realtime_now_ns", fix.elapsedRealtimeNowNanoseconds)
    put("provider", fix.provider)
    put("satellites_used", fix.satellites?.usedInFix)
    put("satellites_in_view", fix.satellites?.inView)
}

fun FieldRunEventLog.appendGnssState(
    state: GnssRecordingState,
    reason: String?,
    provider: String,
    fixCount: Int,
    satellites: GnssSatelliteCounts?,
) = append(FieldRunEventTypes.GNSS_STATE) {
    put("state", state.wireName)
    put("reason", reason)
    put("provider", provider)
    put("fix_count", fixCount)
    put("satellites_used", satellites?.usedInFix)
    put("satellites_in_view", satellites?.inView)
}
