package com.minimappr.field.session.entry

/**
 * What the network pre-flight knows right now. Built by the Android
 * probe from ConnectivityManager callbacks; reduced here so the rules
 * are platform-free and unit-tested.
 */
data class FieldNetworkSnapshot(
    /** Any network with TRANSPORT_WIFI, internet or not (a hotspot with no uplink is fine for a LAN session). */
    val hasWifiNetwork: Boolean,
    /** This phone serves a hotspot or tether: a private IPv4 interface no ConnectivityManager network owns. */
    val hasLocalTetheringInterface: Boolean,
    /** Any validated, internet-capable network (cellular or Wi-Fi with an uplink): the relay is reachable over either. */
    val hasValidatedInternet: Boolean,
    /** Private IPv4 addresses joiners can reach this phone on (Wi-Fi client and hotspot interfaces). */
    val localNetworkIpv4Addresses: List<String>,
) {
    val canHostOnLocalNetwork: Boolean get() = hasWifiNetwork || hasLocalTetheringInterface

    companion object {
        val NONE = FieldNetworkSnapshot(
            hasWifiNetwork = false, hasLocalTetheringInterface = false, hasValidatedInternet = false, localNetworkIpv4Addresses = emptyList(),
        )
    }
}

/** Result of one relay `GET /v1/health` (the HTTP client lives with the relay link; the probe takes it as a function). */
sealed interface RelayHealthCheckOutcome {
    data object Healthy : RelayHealthCheckOutcome
    data class Unreachable(val detail: String) : RelayHealthCheckOutcome
}

/** Relay health as the reducer sees it: not checked yet (or re-checking after a network change), or a last outcome. */
sealed interface RelayHealthState {
    data object NotConfigured : RelayHealthState
    data object Checking : RelayHealthState
    data class Checked(val outcome: RelayHealthCheckOutcome) : RelayHealthState
}

fun reduceWifiHostingReadiness(network: FieldNetworkSnapshot): HostingReadiness =
    if (network.canHostOnLocalNetwork) HostingReadiness.Ready else HostingReadiness.Blocked(listOf(HostingBlocker.NO_WIFI_NETWORK))

/** No internet blocks before relay state: a relay check over no network says nothing new. */
fun reduceCellularHostingReadiness(network: FieldNetworkSnapshot, relayHealth: RelayHealthState): HostingReadiness {
    val blockers = buildList {
        if (relayHealth is RelayHealthState.NotConfigured) add(HostingBlocker.RELAY_NOT_CONFIGURED)
        if (!network.hasValidatedInternet) {
            add(HostingBlocker.NO_INTERNET_CONNECTION)
        } else {
            when (relayHealth) {
                RelayHealthState.NotConfigured -> Unit
                RelayHealthState.Checking -> add(HostingBlocker.RELAY_CHECK_IN_PROGRESS)
                is RelayHealthState.Checked -> if (relayHealth.outcome is RelayHealthCheckOutcome.Unreachable) add(HostingBlocker.RELAY_UNREACHABLE)
            }
        }
    }
    return if (blockers.isEmpty()) HostingReadiness.Ready else HostingReadiness.Blocked(blockers)
}

fun reduceHostingReadiness(network: FieldNetworkSnapshot, relayHealth: RelayHealthState): HostingReadinessByChoice =
    HostingReadinessByChoice(
        wifi = reduceWifiHostingReadiness(network),
        cellular = reduceCellularHostingReadiness(network, relayHealth),
    )
