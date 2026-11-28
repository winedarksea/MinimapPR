package com.minimappr.field.session

import com.minimappr.field.discovery.FieldNsdTxtRecord
import com.minimappr.field.discovery.FieldWireProtocolVersion

/**
 * A host found by NSD (`_minimappr-field._tcp`). `sessionIdHex` (TXT `sid`)
 * lets the joiner insist on that session instead of adopting any answer.
 * Map to the Join list row with `toDiscoveredSession`.
 */
data class DiscoveredFieldHost(
    val serviceName: String,
    val hostAddress: String,
    val port: Int,
    val sessionIdHex: String?,
    val hostNodeId: UInt?,
    /** TXT schema version (`v`). */
    val protocolVersion: String?,
    val hostDisplayName: String? = null,
    val wireProtocolVersion: FieldWireProtocolVersion? = null,
    val appVersion: String? = null,
    /** Host included; null when the TXT record does not say. */
    val memberCount: Int? = null,
) {
    companion object {
        fun fromTxtRecord(serviceName: String, hostAddress: String, port: Int, record: FieldNsdTxtRecord) = DiscoveredFieldHost(
            serviceName = serviceName,
            hostAddress = hostAddress,
            port = port,
            sessionIdHex = record.sessionIdHex,
            hostNodeId = record.hostNodeId,
            protocolVersion = record.txtSchemaVersion,
            hostDisplayName = record.hostDisplayName,
            wireProtocolVersion = record.wireProtocolVersion,
            appVersion = record.appVersion,
            memberCount = record.memberCount,
        )
    }
}
