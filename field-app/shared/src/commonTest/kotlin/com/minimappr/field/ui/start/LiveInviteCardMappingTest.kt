package com.minimappr.field.ui.start

import com.minimappr.field.session.entry.HostJoinCodeDisplay
import com.minimappr.field.session.entry.SessionEntryFailure
import com.minimappr.field.session.entry.SessionEntryPreparationStep
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.session.entry.SessionTransportKind
import com.minimappr.field.ui.live.LiveInviteCardState
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

class LiveInviteCardMappingTest {
    @Test
    fun wifiHostingAdvertisesThisPhonesNameAndItsJoinAddresses() {
        val state = SessionEntryState.HostingWifi(listOf("192.168.1.20:47480"), memberCount = 3)
        assertEquals(LiveInviteCardState.WifiSession("Pixel 7a", listOf("192.168.1.20:47480")), state.liveInviteCard("Pixel 7a"))
    }

    @Test
    fun cellularHostingCarriesTheCodeExpiryAndAttempts() {
        val state = SessionEntryState.HostingCellular(HostJoinCodeDisplay("K7QX-731904", 1_700_000_000_000L, 2, 5), memberCount = 2, relayConnected = true)
        assertEquals(LiveInviteCardState.CellularJoinCode("K7QX-731904", 1_700_000_000_000L, 2, 5), state.liveInviteCard("Pixel 7a"))
    }

    @Test
    fun nobodyButTheHostGetsACard() {
        val notHosting = listOf(
            SessionEntryState.Idle,
            SessionEntryState.Preparing(SessionEntryPreparationStep.OPENING_LOCAL_SERVER),
            SessionEntryState.Joined(SessionTransportKind.CLOUD_RELAY, "Pixel 7a"),
            SessionEntryState.Failed(SessionEntryFailure.NoHostFound),
        )
        notHosting.forEach { assertNull(it.liveInviteCard("Pixel 3a"), "$it") }
    }
}
