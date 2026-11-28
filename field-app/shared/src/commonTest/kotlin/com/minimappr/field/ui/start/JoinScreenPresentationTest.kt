package com.minimappr.field.ui.start

import com.minimappr.field.session.entry.DiscoveredSession
import com.minimappr.field.session.entry.JoinTarget
import com.minimappr.field.session.entry.SessionCompatibility
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class JoinScreenPresentationTest {
    private fun session(id: String, name: String, members: Int?, compatibility: SessionCompatibility) =
        DiscoveredSession(id, name, members, compatibility, JoinTarget.Discovered("192.168.1.$members", 47480, id))

    @Test
    fun rowsShowNameAndPhoneCountAndGreyOutOtherBuilds() {
        val rows = joinSessionRows(
            listOf(
                session("a1", "Pixel 7a", 3, SessionCompatibility.COMPATIBLE),
                session("b2", "Old phone", 1, SessionCompatibility.HOST_RUNS_OTHER_APP_BUILD),
                session("c3", "Pixel 3a", null, SessionCompatibility.UNKNOWN),
            ),
        )
        assertEquals(listOf("Pixel 7a", "Old phone", "Pixel 3a"), rows.map { it.title })
        assertEquals(listOf("3 phones", "1 phone", null), rows.map { it.phoneCountText })
        assertTrue(rows[0].canJoin)
        assertNull(rows[0].blockedReason)
        assertFalse(rows[1].canJoin)
        assertEquals(NEEDS_APP_UPDATE_TEXT, rows[1].blockedReason)
        // A host too old to say its protocol is still joinable; the join gate decides.
        assertTrue(rows[2].canJoin)
        assertEquals(JoinTarget.Discovered("192.168.1.3", 47480, "a1"), rows[0].session.joinTarget)
    }

    @Test
    fun joinCodeDisplayIsUpperCaseWithTheSeparatorAfterTheLookupHalf() {
        val formatter = JoinCodeInputFormatter()
        assertEquals("K7QX-731904", formatter.display("k7qx731904"))
        assertEquals("K7QX-731904", formatter.display("k7qx 731904"))
        assertEquals("K7QX-731904", formatter.display("K7QX-731904"))
        assertEquals("K7QX", formatter.display("k7qx"))
        assertEquals("K7QX-7", formatter.display("k7qx7"))
        assertEquals("K7QX-731904", formatter.display("K7QX-7319045555"))
        assertTrue(formatter.isComplete("k7qx 731904"))
        assertFalse(formatter.isComplete("K7QX-73190"))
    }

    @Test
    fun reformattingTheDisplayedTextIsStable() {
        val formatter = JoinCodeInputFormatter()
        val displayed = formatter.display("k7qx73")
        assertEquals(displayed, formatter.display(formatter.compact(displayed)))
    }
}
