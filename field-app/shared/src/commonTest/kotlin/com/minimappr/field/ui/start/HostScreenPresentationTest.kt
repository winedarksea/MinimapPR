package com.minimappr.field.ui.start

import com.minimappr.field.session.entry.HostingBlocker
import com.minimappr.field.session.entry.HostingChoice
import com.minimappr.field.session.entry.HostingReadiness
import com.minimappr.field.session.entry.HostingReadinessByChoice
import com.minimappr.field.ui.theme.FieldStatusTone
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class HostScreenPresentationTest {
    @Test
    fun cardsCarryThePlansReasonsIncludingTheEarshotCaveat() {
        val (wifi, cellular) = hostChoiceCards(HostingReadinessByChoice(HostingReadiness.Ready, HostingReadiness.Ready))
        assertEquals(HostingChoice.Wifi, wifi.choice)
        assertEquals("Over Wi\u2011Fi", wifi.title)
        assertEquals(listOf("No mobile data, works with no cell signal.", "Everyone must be on the same Wi\u2011Fi or hotspot."), wifi.reasons)
        assertEquals("Over cellular", cellular.title)
        assertTrue("Phones still need to be within earshot of each other to locate sounds." in cellular.reasons)
        assertTrue(wifi.canStart && cellular.canStart)
        assertEquals(FieldStatusTone.OK, wifi.readinessTone)
        assertNull(wifi.blockedExplanation)
    }

    @Test
    fun blockedCardsSayWhyAndCannotStart() {
        val readiness = HostingReadinessByChoice(
            wifi = HostingReadiness.Blocked(listOf(HostingBlocker.NO_WIFI_NETWORK)),
            cellular = HostingReadiness.Blocked(listOf(HostingBlocker.NO_INTERNET_CONNECTION, HostingBlocker.RELAY_UNREACHABLE)),
        )
        val (wifi, cellular) = hostChoiceCards(readiness)
        assertFalse(wifi.canStart)
        assertEquals(HostingBlocker.NO_WIFI_NETWORK.userFacingExplanation, wifi.blockedExplanation)
        assertEquals("Not ready", wifi.readinessLabel)
        assertEquals(FieldStatusTone.WARNING, wifi.readinessTone)
        assertEquals(HostingBlocker.NO_INTERNET_CONNECTION.userFacingExplanation, cellular.blockedExplanation)
    }

    @Test
    fun theCardsButtonSolvesWhatItsTextSays() {
        fun cellularBlockedBy(vararg blockers: HostingBlocker) =
            hostChoiceCards(HostingReadinessByChoice(HostingReadiness.Ready, HostingReadiness.Blocked(blockers.toList())))[1]
        val noAddress = cellularBlockedBy(HostingBlocker.RELAY_NOT_CONFIGURED, HostingBlocker.NO_INTERNET_CONNECTION)
        assertEquals("No relay address is set." to "Set up relay", noAddress.blockedExplanation to noAddress.relaySetupLabel)
        assertEquals("Change relay address", cellularBlockedBy(HostingBlocker.RELAY_UNREACHABLE).relaySetupLabel)
        val noInternet = cellularBlockedBy(HostingBlocker.NO_INTERNET_CONNECTION, HostingBlocker.RELAY_UNREACHABLE)
        assertNull(noInternet.relaySetupLabel, "a new address does not bring the internet back")
        assertEquals("Host over cellular", noInternet.hostLabel)
    }

    @Test
    fun aRelayCheckInFlightReadsAsCheckingNotAProblem() {
        val readiness = HostingReadinessByChoice(HostingReadiness.Ready, HostingReadiness.Blocked(listOf(HostingBlocker.RELAY_CHECK_IN_PROGRESS)))
        val cellular = hostChoiceCards(readiness)[1]
        assertFalse(cellular.canStart)
        assertEquals("Checking", cellular.readinessLabel)
        assertEquals(FieldStatusTone.NEUTRAL, cellular.readinessTone)
    }
}
