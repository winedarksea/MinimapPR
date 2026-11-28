package com.minimappr.field.session.entry

/** What a joiner connects to. */
sealed interface JoinTarget {
    val transport: SessionTransportKind

    /** An NSD answer; `sessionIdHex` (TXT `sid`) makes the joiner insist on that session. */
    data class Discovered(val hostAddress: String, val port: Int, val sessionIdHex: String?) : JoinTarget {
        override val transport get() = SessionTransportKind.LOCAL_WIFI
        val hostAndPort: String get() = "$hostAddress:$port"
    }

    /** Typed `ip:port` (Advanced). */
    data class Address(val hostAndPort: String) : JoinTarget {
        override val transport get() = SessionTransportKind.LOCAL_WIFI
    }

    /** Typed relay join code (`K7QX-731904`), normalized later by the FFI. */
    data class Code(val typedJoinCode: String) : JoinTarget {
        override val transport get() = SessionTransportKind.CLOUD_RELAY
    }
}
