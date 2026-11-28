package com.minimappr.field.session.entry

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class HostingReadinessReductionTest {
    private val offline = FieldNetworkSnapshot.NONE
    private val wifiWithInternet = offline.copy(hasWifiNetwork = true, hasValidatedInternet = true, localNetworkIpv4Addresses = listOf("192.168.1.20"))
    private val cellularOnly = offline.copy(hasValidatedInternet = true)
    private val ownHotspotOverCellular = cellularOnly.copy(hasLocalTetheringInterface = true, localNetworkIpv4Addresses = listOf("10.42.0.1"))
    private val localOnlyWifi = offline.copy(hasWifiNetwork = true)
    private val healthy = RelayHealthState.Checked(RelayHealthCheckOutcome.Healthy)
    private val unreachable = RelayHealthState.Checked(RelayHealthCheckOutcome.Unreachable("refused"))

    private fun blocked(vararg blockers: HostingBlocker) = HostingReadiness.Blocked(blockers.toList())

    @Test
    fun wifiHostingNeedsAnyWifiNetworkOrOwnHotspot() {
        assertEquals(HostingReadiness.Ready, reduceWifiHostingReadiness(wifiWithInternet))
        assertEquals(HostingReadiness.Ready, reduceWifiHostingReadiness(localOnlyWifi))
        assertEquals(HostingReadiness.Ready, reduceWifiHostingReadiness(ownHotspotOverCellular))
        assertEquals(blocked(HostingBlocker.NO_WIFI_NETWORK), reduceWifiHostingReadiness(cellularOnly))
        assertEquals(blocked(HostingBlocker.NO_WIFI_NETWORK), reduceWifiHostingReadiness(offline))
    }

    @Test
    fun cellularHostingNeedsInternetAndAHealthyRelay() {
        assertEquals(HostingReadiness.Ready, reduceCellularHostingReadiness(cellularOnly, healthy))
        assertEquals(HostingReadiness.Ready, reduceCellularHostingReadiness(wifiWithInternet, healthy))
        assertEquals(blocked(HostingBlocker.RELAY_CHECK_IN_PROGRESS), reduceCellularHostingReadiness(cellularOnly, RelayHealthState.Checking))
        assertEquals(blocked(HostingBlocker.RELAY_UNREACHABLE), reduceCellularHostingReadiness(cellularOnly, unreachable))
    }

    @Test
    fun noInternetHidesRelayStateButNotMissingConfiguration() {
        assertEquals(blocked(HostingBlocker.NO_INTERNET_CONNECTION), reduceCellularHostingReadiness(localOnlyWifi, unreachable))
        assertEquals(blocked(HostingBlocker.NO_INTERNET_CONNECTION), reduceCellularHostingReadiness(offline, RelayHealthState.Checking))
        assertEquals(
            blocked(HostingBlocker.RELAY_NOT_CONFIGURED, HostingBlocker.NO_INTERNET_CONNECTION),
            reduceCellularHostingReadiness(offline, RelayHealthState.NotConfigured),
        )
        assertEquals(blocked(HostingBlocker.RELAY_NOT_CONFIGURED), reduceCellularHostingReadiness(cellularOnly, RelayHealthState.NotConfigured))
    }

    @Test
    fun bothCardsReduceIndependently() {
        val readiness = reduceHostingReadiness(cellularOnly, healthy)
        assertEquals(blocked(HostingBlocker.NO_WIFI_NETWORK), readiness.forChoice(HostingChoice.Wifi))
        assertEquals(HostingReadiness.Ready, readiness.forChoice(HostingChoice.Cellular))
        assertEquals(HostingChoice.Cellular.transport, SessionTransportKind.CLOUD_RELAY)
    }

    @Test
    fun blockedExplainsItsFirstBlockerAndIsNeverEmpty() {
        assertEquals(
            HostingBlocker.RELAY_NOT_CONFIGURED.userFacingExplanation,
            blocked(HostingBlocker.RELAY_NOT_CONFIGURED, HostingBlocker.NO_INTERNET_CONNECTION).primaryExplanation,
        )
        assertFailsWith<IllegalArgumentException> { HostingReadiness.Blocked(emptyList()) }
    }
}
