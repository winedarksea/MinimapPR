package com.minimappr.field.session.entry

/** How this phone reaches the session. `wireName` is the launch extra `transport` and the SESSION_ENTRY `transport` key. */
enum class SessionTransportKind(val wireName: String) {
    LOCAL_WIFI("lan"),
    CLOUD_RELAY("relay"),
    ;

    companion object {
        fun fromWireName(wireName: String): SessionTransportKind? = entries.firstOrNull { it.wireName == wireName }
    }
}
