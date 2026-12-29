package com.minimappr.field.permissions

import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.permissions.FieldForegroundServiceType.LOCATION
import com.minimappr.field.permissions.FieldForegroundServiceType.MEDIA_PLAYBACK
import com.minimappr.field.permissions.FieldForegroundServiceType.MICROPHONE
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

class FieldForegroundServiceTypesTest {
    @Test
    fun theLocationTypeNeedsTheGrantAndAModeThatUsesIt() {
        assertEquals(setOf(MICROPHONE), foregroundServiceTypesFor(FieldServiceMode.CAPTURE, locationGranted = false))
        assertEquals(setOf(MICROPHONE, LOCATION), foregroundServiceTypesFor(FieldServiceMode.CAPTURE, locationGranted = true))
        assertEquals(setOf(MICROPHONE, MEDIA_PLAYBACK, LOCATION), foregroundServiceTypesFor(FieldServiceMode.SESSION, locationGranted = true))
        assertEquals(setOf(MICROPHONE, MEDIA_PLAYBACK, LOCATION), foregroundServiceTypesFor(FieldServiceMode.CHIRP_LAB, locationGranted = true))
    }

    @Test
    fun aGrantDuringARunAddsLocationOnce() {
        val started = foregroundServiceTypesFor(FieldServiceMode.CAPTURE, locationGranted = false)
        val adopted = foregroundServiceTypesToAdopt(started, FieldServiceMode.CAPTURE, locationGranted = true)
        assertEquals(setOf(MICROPHONE, LOCATION), adopted)
        assertNull(foregroundServiceTypesToAdopt(adopted!!, FieldServiceMode.CAPTURE, locationGranted = true))
    }

    @Test
    fun nothingIsAdoptedWithoutANewGrantAndNoTypeIsEverDropped() {
        assertNull(foregroundServiceTypesToAdopt(setOf(MICROPHONE), FieldServiceMode.CAPTURE, locationGranted = false))
        assertNull(foregroundServiceTypesToAdopt(setOf(MICROPHONE, LOCATION), FieldServiceMode.CAPTURE, locationGranted = false))
        assertEquals(
            setOf(MICROPHONE, MEDIA_PLAYBACK, LOCATION),
            foregroundServiceTypesToAdopt(setOf(MICROPHONE, MEDIA_PLAYBACK), FieldServiceMode.CHIRP_LAB, locationGranted = true),
        )
    }
}
