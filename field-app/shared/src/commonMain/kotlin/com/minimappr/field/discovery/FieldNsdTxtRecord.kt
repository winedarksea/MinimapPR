package com.minimappr.field.discovery

/** NSD TXT keys (joiner contract). Short keys: DNS-SD caps each `key=value` at 255 bytes. */
object FieldNsdTxtKeys {
    /** TXT schema version (`FieldSessionConfiguration.nsdTxtProtocolVersion`), not the wire protocol. */
    const val PROTOCOL_VERSION = "v"
    const val HOST_NODE_ID = "hid"

    /** 32 hex digits: the full 16-byte session id, so the joiner can insist on it. */
    const val SESSION_ID = "sid"

    /** Host phone's display name (UTF-8, truncated to [FieldNsdTxtLimits.MAXIMUM_HOST_DISPLAY_NAME_BYTES]). */
    const val HOST_DISPLAY_NAME = "name"

    /** Wire protocol `major.minor`; a joiner on another minor is refused by the host's join gate. */
    const val WIRE_PROTOCOL_VERSION = "wp"
    const val APP_VERSION = "av"

    /** Phones in the session, host included. */
    const val MEMBER_COUNT = "mc"
}

/** DNS-SD caps one TXT string at 255 bytes including `key=`; these leave headroom for a long phone name. */
object FieldNsdTxtLimits {
    const val MAXIMUM_HOST_DISPLAY_NAME_BYTES = 63
    const val MAXIMUM_APP_VERSION_BYTES = 63
}

/** The field-app's wire protocol version (FFI `field_protocol_version()`), as carried in TXT `wp`. */
data class FieldWireProtocolVersion(val major: Int, val minor: Int) {
    val txtValue: String get() = "$major.$minor"

    companion object {
        fun parseTxtValue(text: String): FieldWireProtocolVersion? {
            val parts = text.split('.')
            if (parts.size != 2) return null
            val major = parts[0].toIntOrNull() ?: return null
            val minor = parts[1].toIntOrNull() ?: return null
            return FieldWireProtocolVersion(major, minor)
        }
    }
}

/**
 * Everything a Wi-Fi host advertises. There is deliberately no transport
 * field: only the LAN WebSocket host has a port to advertise, so a cloud
 * relay session can never be built into a record.
 */
data class FieldNsdTxtRecord(
    val txtSchemaVersion: String?,
    val hostNodeId: UInt?,
    val sessionIdHex: String?,
    val hostDisplayName: String?,
    val wireProtocolVersion: FieldWireProtocolVersion?,
    val appVersion: String?,
    val memberCount: Int?,
) {
    /** Attribute map for `NsdServiceInfo.setAttribute`; absent values are left out, long text truncated on a UTF-8 boundary. */
    fun toAttributes(): Map<String, String> = buildMap {
        txtSchemaVersion?.let { put(FieldNsdTxtKeys.PROTOCOL_VERSION, it) }
        hostNodeId?.let { put(FieldNsdTxtKeys.HOST_NODE_ID, it.toString()) }
        sessionIdHex?.let { put(FieldNsdTxtKeys.SESSION_ID, it) }
        hostDisplayName?.let { put(FieldNsdTxtKeys.HOST_DISPLAY_NAME, truncateUtf8(it, FieldNsdTxtLimits.MAXIMUM_HOST_DISPLAY_NAME_BYTES)) }
        wireProtocolVersion?.let { put(FieldNsdTxtKeys.WIRE_PROTOCOL_VERSION, it.txtValue) }
        appVersion?.let { put(FieldNsdTxtKeys.APP_VERSION, truncateUtf8(it, FieldNsdTxtLimits.MAXIMUM_APP_VERSION_BYTES)) }
        memberCount?.let { put(FieldNsdTxtKeys.MEMBER_COUNT, it.toString()) }
    }

    companion object {
        /** From `NsdServiceInfo.attributes` (values may be null for a bare key). Unparseable values read as absent. */
        fun fromAttributes(attributes: Map<String, ByteArray?>): FieldNsdTxtRecord {
            fun text(key: String): String? = attributes[key]?.decodeToString()?.takeIf { it.isNotEmpty() }
            return FieldNsdTxtRecord(
                txtSchemaVersion = text(FieldNsdTxtKeys.PROTOCOL_VERSION),
                hostNodeId = text(FieldNsdTxtKeys.HOST_NODE_ID)?.toUIntOrNull(),
                sessionIdHex = text(FieldNsdTxtKeys.SESSION_ID),
                hostDisplayName = text(FieldNsdTxtKeys.HOST_DISPLAY_NAME),
                wireProtocolVersion = text(FieldNsdTxtKeys.WIRE_PROTOCOL_VERSION)?.let(FieldWireProtocolVersion::parseTxtValue),
                appVersion = text(FieldNsdTxtKeys.APP_VERSION),
                memberCount = text(FieldNsdTxtKeys.MEMBER_COUNT)?.toIntOrNull()?.takeIf { it > 0 },
            )
        }
    }
}

/** Cuts to at most `maximumBytes` of UTF-8 without splitting a code point. */
internal fun truncateUtf8(text: String, maximumBytes: Int): String {
    val encoded = text.encodeToByteArray()
    if (encoded.size <= maximumBytes) return text
    var end = maximumBytes
    // Back up over UTF-8 continuation bytes (10xxxxxx) to a code point start.
    while (end > 0 && (encoded[end].toInt() and 0xC0) == 0x80) end--
    return encoded.decodeToString(0, end)
}
