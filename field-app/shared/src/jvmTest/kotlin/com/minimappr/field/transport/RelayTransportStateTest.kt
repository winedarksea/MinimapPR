package com.minimappr.field.transport

import kotlin.test.Test
import kotlin.test.assertEquals

class RelayTransportStateTest {
    @Test
    fun aBrowserIsCountedApartWhileItIsConnectedAndIsStillOneWhenItReturns() {
        val both = RelayTransportState(isHost = true, connectedPeerIds = setOf(2u, 3u), browserPeerIds = setOf(3u))
        assertEquals(1 to 1, both.connectedPhoneCount to both.connectedBrowserCount)
        val browserLeft = both.copy(connectedPeerIds = setOf(2u))
        assertEquals(1 to 0, browserLeft.connectedPhoneCount to browserLeft.connectedBrowserCount)
        val onlyBrowserBack = both.copy(connectedPeerIds = setOf(3u))
        assertEquals(0 to 1, onlyBrowserBack.connectedPhoneCount to onlyBrowserBack.connectedBrowserCount)
    }
}
