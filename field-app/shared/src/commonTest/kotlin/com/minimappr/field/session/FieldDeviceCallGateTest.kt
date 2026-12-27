package com.minimappr.field.session

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class FieldDeviceCallGateTest {
    private var releaseCount = 0
    private val gate = FieldDeviceCallGate { releaseCount++ }

    @Test
    fun callsOverlap() {
        assertTrue(gate.tryEnter())
        assertTrue(gate.tryEnter(), "a second call does not wait for the first")
        gate.leave()
        gate.leave()
        assertEquals(0, releaseCount, "open and idle: kept")
        assertTrue(gate.tryEnter())
    }

    @Test
    fun theLastCallInProgressReleasesAClosedDevice() {
        gate.tryEnter()
        gate.tryEnter()
        assertTrue(gate.close())
        assertFalse(gate.tryEnter(), "no new call once closed")
        gate.leave()
        assertEquals(0, releaseCount, "one call still uses the device")
        gate.leave()
        assertEquals(1, releaseCount)
    }

    @Test
    fun closingAnIdleDeviceReleasesItOnce() {
        assertTrue(gate.close())
        assertFalse(gate.close())
        assertEquals(1, releaseCount)
        assertTrue(gate.isClosed)
    }
}
