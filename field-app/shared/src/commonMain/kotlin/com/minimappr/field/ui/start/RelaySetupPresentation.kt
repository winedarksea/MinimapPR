package com.minimappr.field.ui.start

import com.minimappr.field.session.entry.HostingBlocker
import com.minimappr.field.session.entry.HostingReadiness
import com.minimappr.field.ui.WI_FI

/** Whether a join code can lead anywhere right now, shown before the code is typed. */
sealed interface CellularJoinAvailability {
    data object Available : CellularJoinAvailability

    data object NeedsRelayAddress : CellularJoinAvailability

    /** Joining may still be tried; the readiness check can be older than the network. */
    data class Doubtful(val explanation: String, val relayAddressMayBeWrong: Boolean) : CellularJoinAvailability
}

/** The saved address decides first: the readiness check may not have seen a new one yet. */
fun cellularJoinAvailability(savedRelayAddress: String?, cellularReadiness: HostingReadiness): CellularJoinAvailability {
    if (savedRelayAddress == null) return CellularJoinAvailability.NeedsRelayAddress
    val blockers = (cellularReadiness as? HostingReadiness.Blocked)?.blockers.orEmpty()
    return when {
        HostingBlocker.NO_INTERNET_CONNECTION in blockers ->
            CellularJoinAvailability.Doubtful(HostingBlocker.NO_INTERNET_CONNECTION.userFacingExplanation, relayAddressMayBeWrong = false)
        HostingBlocker.RELAY_UNREACHABLE in blockers ->
            CellularJoinAvailability.Doubtful(HostingBlocker.RELAY_UNREACHABLE.userFacingExplanation, relayAddressMayBeWrong = true)
        else -> CellularJoinAvailability.Available
    }
}

private val relayAddressSchemes = listOf("https://", "http://")

/** Why [typedAddress] cannot be a relay address, or null. The same shape `RelayBaseUrl` accepts when a session starts. */
fun relayAddressProblem(typedAddress: String): String? {
    val address = typedAddress.trim()
    val scheme = relayAddressSchemes.firstOrNull(address::startsWith) ?: return RelaySetupCopy.NEEDS_SCHEME
    val host = address.removePrefix(scheme).trimEnd('/')
    return if (host.isEmpty() || host.any(Char::isWhitespace)) RelaySetupCopy.NEEDS_HOST else null
}

object RelaySetupCopy {
    const val TITLE = "Set up relay"
    const val EXPLANATION =
        "Cellular sessions meet at a relay, a small server on the internet. This app has none built in. " +
            "Ask the person hosting, or whoever runs your group's relay, for its address. All phones of a session need the same one."
    const val WIFI_ALTERNATIVE = "On the same $WI_FI or hotspot you don't need a relay: use a $WI_FI session."
    const val ADDRESS_LABEL = "Relay address"
    const val ADDRESS_EXAMPLE = "https://relay.example.org"
    const val SAVE = "Save"
    const val NEEDS_SCHEME = "The address starts with https:// (or http:// for a relay on your own network)."
    const val NEEDS_HOST = "Add the relay's name or number after https://, without spaces."
    const val NOT_SAVED = "The address could not be saved."
    const val NEEDED_BEFORE_CODE = "Joining by code needs a relay address, and none is set on this phone."
    const val CHANGE_ADDRESS = "Change relay address"
}
