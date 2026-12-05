package com.minimappr.field.location

import com.minimappr.field.FieldLocationConfiguration
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class FieldSessionLocationTrackerTest {
    private val forwarded = mutableListOf<Pair<FieldLocationFix, Long>>()
    private val persisted = mutableListOf<FieldStoredLocationFix>()
    private var deviceAccepts = true

    private fun tracker(stored: FieldStoredLocationFix? = null) = FieldSessionLocationTracker(
        FieldLocationConfiguration(), stored, permissionGranted = true, persistFix = { persisted += it },
    ) { fix, monotonicNs -> forwarded += fix to monotonicNs; deviceAccepts }

    private fun fix(accuracyMeters: Float, approximate: Boolean = false) = FieldLocationFix(
        latitudeDegrees = 44.987, longitudeDegrees = -93.258, altitudeMeters = 260.0, horizontalAccuracyMeters = accuracyMeters,
        utcTimeMilliseconds = 1_000L, elapsedRealtimeNanoseconds = 50_000_000_000L, isApproximate = approximate,
    )

    @Test
    fun bootTimeMapsOntoMonotonicByTheCurrentSuspendOffset() {
        // 7 s suspended since boot: BOOTTIME runs 7 s ahead of MONOTONIC.
        assertEquals(43_000_000_000L, bootTimeToMonotonicNanoseconds(50_000_000_000L, 60_000_000_000L, 53_000_000_000L))
    }

    @Test
    fun aPreciseAccurateFixIsForwardedWithItsMonotonicTime() {
        val tracker = tracker()
        tracker.onFix(fix(accuracyMeters = 4f), "fused", elapsedRealtimeNowNanoseconds = 60_000_000_000L, monotonicNowNanoseconds = 53_000_000_000L)
        assertEquals(43_000_000_000L, forwarded.single().second)
        assertTrue(tracker.status.value.forwardedToMesh)
        assertEquals("fused", tracker.status.value.source)
        assertEquals(1, persisted.size)
    }

    @Test
    fun approximateOrInaccurateFixesFeedTheRegionalCheckButNeverTheMesh() {
        val tracker = tracker()
        tracker.onFix(fix(accuracyMeters = 2_000f, approximate = true), "fused", 0L, 0L)
        tracker.onFix(fix(accuracyMeters = 30.5f), "fused", 0L, 0L)
        assertTrue(forwarded.isEmpty())
        assertFalse(tracker.status.value.forwardedToMesh)
        assertEquals(30.5f, tracker.status.value.latestFix?.horizontalAccuracyMeters)
        assertEquals(2, persisted.size, "every fix is kept for the next start")
    }

    @Test
    fun exactlyTheAccuracyLimitQualifies() {
        assertTrue(fix(accuracyMeters = 30f).qualifiesForMeshLayout(30f))
        assertFalse(fix(accuracyMeters = 30f, approximate = true).qualifiesForMeshLayout(30f))
    }

    @Test
    fun aRefusedFixIsNotReportedAsForwarded() {
        deviceAccepts = false
        val tracker = tracker()
        tracker.onFix(fix(accuracyMeters = 4f), "fused", 0L, 0L)
        assertEquals(1, forwarded.size)
        assertFalse(tracker.status.value.forwardedToMesh)
    }

    @Test
    fun theStoredFixIsTheStartingPoint() {
        val stored = FieldStoredLocationFix(1.0, 2.0, 1_500f, 5L, isApproximate = true)
        assertEquals(FieldLocationStatus.SOURCE_STORED, tracker(stored).status.value.source)
        assertEquals(stored, tracker(stored).status.value.latestFix)
        assertNull(tracker().status.value.latestFix)
        assertEquals(FieldLocationStatus.SOURCE_NONE, tracker().status.value.source)
    }
}
