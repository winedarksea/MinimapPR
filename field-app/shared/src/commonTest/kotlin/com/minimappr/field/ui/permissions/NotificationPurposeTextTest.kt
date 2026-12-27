package com.minimappr.field.ui.permissions

import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.permissions.FieldRuntimePermission
import kotlin.test.Test
import kotlin.test.assertTrue

class NotificationPurposeTextTest {
    private fun textFor(vararg reported: FieldReportableSoundCategory) = FieldPermissionText.purpose(FieldRuntimePermission.NOTIFICATIONS, reported.toSet())

    @Test
    fun onlyAlertsThatCanComeAreNamed() {
        val birdsOnly = textFor(FieldReportableSoundCategory.BIRDS)
        assertTrue(birdsOnly.startsWith("Shows the latest sound and a Stop button"), birdsOnly)
        val withDrones = textFor(FieldReportableSoundCategory.BIRDS, FieldReportableSoundCategory.DRONE)
        assertTrue(withDrones.startsWith("Shows the latest sound, alerts for drones, and a Stop button"), withDrones)
        val withBoth = textFor(FieldReportableSoundCategory.DRONE, FieldReportableSoundCategory.GUNSHOT_EXPLOSION)
        assertTrue("alerts for drones and gunshots, and" in withBoth, withBoth)
    }
}
