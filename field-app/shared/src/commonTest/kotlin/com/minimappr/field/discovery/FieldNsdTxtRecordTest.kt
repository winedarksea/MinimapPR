package com.minimappr.field.discovery

import com.minimappr.field.session.DiscoveredFieldHost
import com.minimappr.field.session.entry.JoinTarget
import com.minimappr.field.session.entry.SessionCompatibility
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class FieldNsdTxtRecordTest {
    private val localVersion = FieldWireProtocolVersion(major = 1, minor = 4)
    private val fullRecord = FieldNsdTxtRecord(
        txtSchemaVersion = "1",
        hostNodeId = 3_000_000_000u,
        sessionIdHex = "00112233445566778899aabbccddeeff",
        hostDisplayName = "Colin's Pixel 7a",
        wireProtocolVersion = localVersion,
        appVersion = "0.3.0-dev",
        memberCount = 3,
    )

    private fun roundTrip(record: FieldNsdTxtRecord): FieldNsdTxtRecord =
        FieldNsdTxtRecord.fromAttributes(record.toAttributes().mapValues { (_, value) -> value.encodeToByteArray() })

    @Test
    fun everyFieldRoundTripsThroughAttributes() {
        assertEquals(fullRecord, roundTrip(fullRecord))
        assertEquals(
            mapOf("v" to "1", "hid" to "3000000000", "sid" to "00112233445566778899aabbccddeeff", "name" to "Colin's Pixel 7a",
                "wp" to "1.4", "av" to "0.3.0-dev", "mc" to "3"),
            fullRecord.toAttributes(),
        )
    }

    @Test
    fun anOlderHostsRecordLeavesNewFieldsNull() {
        val legacy = FieldNsdTxtRecord.fromAttributes(mapOf("v" to "1".encodeToByteArray(), "hid" to "7".encodeToByteArray(), "sid" to "ab".encodeToByteArray()))
        assertEquals(7u, legacy.hostNodeId)
        assertNull(legacy.hostDisplayName)
        assertNull(legacy.wireProtocolVersion)
        assertNull(legacy.appVersion)
        assertNull(legacy.memberCount)
    }

    @Test
    fun malformedOrBareValuesReadAsAbsent() {
        val record = FieldNsdTxtRecord.fromAttributes(
            mapOf("wp" to "4".encodeToByteArray(), "mc" to "zero".encodeToByteArray(), "name" to null, "hid" to "-1".encodeToByteArray()),
        )
        assertNull(record.wireProtocolVersion)
        assertNull(record.memberCount)
        assertNull(record.hostDisplayName)
        assertNull(record.hostNodeId)
        assertNull(FieldNsdTxtRecord.fromAttributes(mapOf("mc" to "0".encodeToByteArray())).memberCount)
    }

    @Test
    fun longDisplayNameIsCutOnACodePointBoundary() {
        val name = "é".repeat(40) // 80 bytes of UTF-8
        val encoded = fullRecord.copy(hostDisplayName = name).toAttributes().getValue("name")
        assertTrue(encoded.encodeToByteArray().size <= FieldNsdTxtLimits.MAXIMUM_HOST_DISPLAY_NAME_BYTES)
        assertEquals("é".repeat(31), encoded)
    }

    @Test
    fun compatibilityFollowsTheWireProtocolVersion() {
        assertEquals(SessionCompatibility.COMPATIBLE, sessionCompatibility(localVersion, localVersion))
        assertEquals(SessionCompatibility.HOST_RUNS_OTHER_APP_BUILD, sessionCompatibility(FieldWireProtocolVersion(1, 3), localVersion))
        assertEquals(SessionCompatibility.HOST_RUNS_OTHER_APP_BUILD, sessionCompatibility(FieldWireProtocolVersion(2, 4), localVersion))
        assertEquals(SessionCompatibility.UNKNOWN, sessionCompatibility(null, localVersion))
    }

    @Test
    fun discoveredHostMapsToAJoinListRow() {
        val host = DiscoveredFieldHost.fromTxtRecord("MinimapPR Field Pixel", "192.168.1.20", 47_480, fullRecord)
        val session = host.toDiscoveredSession(localVersion)
        assertEquals(fullRecord.sessionIdHex, session.stableId)
        assertEquals("Colin's Pixel 7a", session.hostDisplayName)
        assertEquals(3, session.memberCount)
        assertEquals(SessionCompatibility.COMPATIBLE, session.compatibility)
        assertEquals(JoinTarget.Discovered("192.168.1.20", 47_480, fullRecord.sessionIdHex), session.joinTarget)
        assertTrue(session.canJoin)
    }

    @Test
    fun hostWithoutTxtExtrasFallsBackToServiceNameAndUnknown() {
        val bare = DiscoveredFieldHost("MinimapPR Field A03s", "192.168.1.21", 47_480, null, null, null)
        val session = bare.toDiscoveredSession(localVersion)
        assertEquals("MinimapPR Field A03s", session.stableId)
        assertEquals("MinimapPR Field A03s", session.hostDisplayName)
        assertNull(session.memberCount)
        assertEquals(SessionCompatibility.UNKNOWN, session.compatibility)
        assertTrue(session.canJoin)
    }

    @Test
    fun joinListPutsJoinableFirstAndDropsDuplicateSessions() {
        val other = DiscoveredFieldHost.fromTxtRecord(
            "b", "10.0.0.2", 1, fullRecord.copy(sessionIdHex = "ff", hostDisplayName = "Aardvark", wireProtocolVersion = FieldWireProtocolVersion(1, 3)),
        )
        val first = DiscoveredFieldHost.fromTxtRecord("c", "10.0.0.3", 1, fullRecord.copy(sessionIdHex = "01", hostDisplayName = "zed"))
        val renamedDuplicate = first.copy(serviceName = "c (2)")
        val second = DiscoveredFieldHost.fromTxtRecord("d", "10.0.0.4", 1, fullRecord.copy(sessionIdHex = "02", hostDisplayName = "Bob"))
        val sessions = discoveredSessionsFrom(listOf(other, first, renamedDuplicate, second), localVersion)
        assertEquals(listOf("Bob", "zed", "Aardvark"), sessions.map { it.hostDisplayName })
        assertFalse(sessions.last().canJoin)
    }

    @Test
    fun wireProtocolVersionParsesOnlyMajorDotMinor() {
        assertEquals(FieldWireProtocolVersion(1, 4), FieldWireProtocolVersion.parseTxtValue("1.4"))
        assertNull(FieldWireProtocolVersion.parseTxtValue("1"))
        assertNull(FieldWireProtocolVersion.parseTxtValue("1.4.0"))
        assertNull(FieldWireProtocolVersion.parseTxtValue("a.b"))
    }
}
