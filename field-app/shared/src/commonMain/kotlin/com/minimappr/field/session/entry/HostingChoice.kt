package com.minimappr.field.session.entry

/** The two Host cards. Each maps to exactly one transport. */
sealed interface HostingChoice {
    val transport: SessionTransportKind

    /** Same Wi-Fi network or hotspot; no mobile data. Advertised by NSD. */
    data object Wifi : HostingChoice {
        override val transport = SessionTransportKind.LOCAL_WIFI
    }

    /** Sealed Cloudflare relay with a join code. Never advertised on the LAN. */
    data object Cellular : HostingChoice {
        override val transport = SessionTransportKind.CLOUD_RELAY
    }

    companion object {
        val all: List<HostingChoice> = listOf(Wifi, Cellular)
    }
}
