package com.minimappr.field.location

import com.minimappr.field.json.JsonObjectBuilder
import com.minimappr.field.recording.FieldRunEventLog
import kotlin.test.Test
import kotlin.test.assertEquals

class GnssRunEventsTest {
    private val lines = mutableListOf<String>()
    private val log = object : FieldRunEventLog {
        override fun append(type: String, fields: JsonObjectBuilder.() -> Unit) {
            lines += JsonObjectBuilder().apply { put("type", type); fields() }.build()
        }
    }

    @Test
    fun aFixCarriesEveryValueAndNullForWhatIsMissing() {
        log.appendGnssFix(
            GnssFixRecord(
                latitudeDegrees = 1.5, longitudeDegrees = 2.5, altitudeMeters = null, horizontalAccuracyMeters = 3.0,
                verticalAccuracyMeters = null, utcMilliseconds = 1_000, elapsedRealtimeNanoseconds = 2_000,
                elapsedRealtimeNowNanoseconds = 2_500, provider = "gps", satellites = null,
            ),
        )
        assertEquals(
            """{"type":"gnss_fix","latitude_deg":1.5,"longitude_deg":2.5,"altitude_m":null,"horizontal_accuracy_m":3.0,""" +
                """"vertical_accuracy_m":null,"utc_ms":1000,"elapsed_realtime_ns":2000,"elapsed_realtime_now_ns":2500,""" +
                """"provider":"gps","satellites_used":null,"satellites_in_view":null}""",
            lines.single(),
        )
    }

    @Test
    fun theStateLineSaysWhyThereAreNoFixes() {
        log.appendGnssState(GnssRecordingState.UNAVAILABLE, "no precise location permission", "gps", 0, GnssSatelliteCounts(3, 12))
        assertEquals(
            """{"type":"gnss_state","state":"unavailable","reason":"no precise location permission","provider":"gps",""" +
                """"fix_count":0,"satellites_used":3,"satellites_in_view":12}""",
            lines.single(),
        )
    }
}
