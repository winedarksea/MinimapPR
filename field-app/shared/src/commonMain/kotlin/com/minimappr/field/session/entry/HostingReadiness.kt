package com.minimappr.field.session.entry

import com.minimappr.field.ui.WI_FI

/** Why a Host card cannot start yet. `userFacingExplanation` is the line the card shows under its title. */
enum class HostingBlocker(val wireName: String, val userFacingExplanation: String) {
    NO_WIFI_NETWORK("no_wifi_network", "Join a $WI_FI network or turn on a hotspot."),
    NO_INTERNET_CONNECTION("no_internet_connection", "No internet connection. Turn on mobile data."),
    RELAY_NOT_CONFIGURED("relay_not_configured", "No relay address is set."),

    /** Cellular hosting waits for one successful health check, so the card never says Ready on a dead relay. */
    RELAY_CHECK_IN_PROGRESS("relay_check_in_progress", "Checking the session relay…"),
    RELAY_UNREACHABLE("relay_unreachable", "The session relay isn't answering. Try again in a moment."),
}

/** Pre-flight result for one [HostingChoice]. */
sealed interface HostingReadiness {
    data object Ready : HostingReadiness

    /** Never empty; blockers are in the order the user should fix them. */
    data class Blocked(val blockers: List<HostingBlocker>) : HostingReadiness {
        init {
            require(blockers.isNotEmpty()) { "Blocked needs at least one blocker" }
        }

        val primaryExplanation: String get() = blockers.first().userFacingExplanation
    }
}

/** Readiness of both Host cards at once. */
data class HostingReadinessByChoice(val wifi: HostingReadiness, val cellular: HostingReadiness) {
    fun forChoice(choice: HostingChoice): HostingReadiness = when (choice) {
        HostingChoice.Wifi -> wifi
        HostingChoice.Cellular -> cellular
    }
}
