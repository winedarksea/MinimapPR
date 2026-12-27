package com.minimappr.field.session.entry

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class SessionEntryStatusJsonTest {
    private val contractKeys = listOf(
        "transport", "state", "join_code", "join_code_expires_at_unix_ms", "member_count",
        "failed_attempts", "maximum_failed_attempts", "relay_connected", "failure_reason",
    )

    @Test
    fun cellularHostMatchesTheBenchContractLine() {
        val state = SessionEntryState.HostingCellular(
            joinCode = HostJoinCodeDisplay("ABCD-123456", expiresAtUnixMs = 1_795_790_867_000, failedAttempts = 1, maximumFailedAttempts = 5),
            memberCount = 3,
            relayConnected = true,
        )
        assertEquals(
            "SESSION_ENTRY {\"transport\":\"relay\",\"state\":\"hosting_cellular\",\"join_code\":\"ABCD-123456\"," +
                "\"join_code_expires_at_unix_ms\":1795790867000,\"member_count\":3,\"failed_attempts\":1," +
                "\"maximum_failed_attempts\":5,\"relay_connected\":true,\"failure_reason\":null," +
                "\"failure_detail\":null,\"preparing_step\":null,\"host_display_name\":null,\"join_addresses\":null}",
            state.toSessionEntryDumpsysLine(),
        )
    }

    @Test
    fun everyStateCarriesEveryContractKeyInOrder() {
        val states = listOf(
            SessionEntryState.Idle,
            SessionEntryState.Preparing(SessionEntryPreparationStep.ISSUING_JOIN_CODE, SessionTransportKind.CLOUD_RELAY),
            SessionEntryState.HostingWifi(listOf("192.168.1.20:47480"), memberCount = 2),
            SessionEntryState.Joined(SessionTransportKind.LOCAL_WIFI, "Pixel 7a"),
            SessionEntryState.Failed(SessionEntryFailure.WrongJoinCode(remainingAttempts = null), SessionTransportKind.CLOUD_RELAY),
        )
        for (state in states) {
            val json = state.toSessionEntryJson()
            val positions = contractKeys.map { json.indexOf("\"$it\":") }
            assertTrue(positions.all { it >= 0 }, "missing contract key in $json")
            assertEquals(positions.sorted(), positions, "contract keys out of order in $json")
        }
    }

    @Test
    fun wifiHostReportsLanTransportMemberCountAndAddresses() {
        val json = SessionEntryState.HostingWifi(listOf("192.168.1.20:47480"), memberCount = 2).toSessionEntryJson()
        assertTrue(json.startsWith("{\"transport\":\"lan\",\"state\":\"hosting_wifi\",\"join_code\":null,"))
        assertTrue("\"member_count\":2," in json)
        assertTrue("\"join_addresses\":[\"192.168.1.20:47480\"]" in json)
    }

    @Test
    fun failureReportsWireNameAndDetail() {
        val json = SessionEntryState.Failed(SessionEntryFailure.RelayUnreachable("timeout"), SessionTransportKind.CLOUD_RELAY).toSessionEntryJson()
        assertTrue("\"state\":\"failed\"" in json)
        assertTrue("\"failure_reason\":\"relay_unreachable\",\"failure_detail\":\"timeout\"" in json)
    }

    @Test
    fun idleHasNoTransportAndJoinedHasNoMemberCount() {
        assertTrue(SessionEntryState.Idle.toSessionEntryJson().startsWith("{\"transport\":null,\"state\":\"idle\""))
        val joined = SessionEntryState.Joined(SessionTransportKind.CLOUD_RELAY, "Host \"A\"").toSessionEntryJson()
        assertTrue("\"member_count\":null" in joined)
        assertTrue("\"host_display_name\":\"Host \\\"A\\\"\"" in joined)
    }

    @Test
    fun failureWireNamesAreUniqueSnakeCase() {
        val failures = listOf(
            SessionEntryFailure.WrongJoinCode(2), SessionEntryFailure.JoinCodeMalformed, SessionEntryFailure.JoinCodeExpired,
            SessionEntryFailure.JoinCodeExhausted, SessionEntryFailure.RelayNotConfigured, SessionEntryFailure.RelayUnreachable(null),
            SessionEntryFailure.NoInternetConnection, SessionEntryFailure.NoWifiNetwork, SessionEntryFailure.NoHostFound,
            SessionEntryFailure.HostUnreachable(null), SessionEntryFailure.RelayHostGaveNoAnswer, SessionEntryFailure.NoHostAtAddress("192.0.2.7:9", addressWasTyped = true), SessionEntryFailure.NeedsAppUpdate, SessionEntryFailure.HostEndedSession,
            SessionEntryFailure.PermissionDenied(SessionEntryPermission.MICROPHONE), SessionEntryFailure.AudioStartFailed(null),
            SessionEntryFailure.Unexpected("x"),
        )
        assertEquals(failures.size, failures.map { it.wireName }.toSet().size)
        assertTrue(failures.all { Regex("[a-z_]+").matches(it.wireName) && it.userFacingExplanation.isNotBlank() })
        assertTrue("2 tries left" in SessionEntryFailure.WrongJoinCode(2).userFacingExplanation)
    }

    @Test
    fun transportWireNamesMatchLaunchExtras() {
        assertEquals(SessionTransportKind.LOCAL_WIFI, SessionTransportKind.fromWireName("lan"))
        assertEquals(SessionTransportKind.CLOUD_RELAY, SessionTransportKind.fromWireName("relay"))
        assertEquals(null, SessionTransportKind.fromWireName("auto"))
    }

    @Test
    fun joinCodeExpiryAndExhaustion() {
        val code = HostJoinCodeDisplay("K7QX-731904", expiresAtUnixMs = 10_000, failedAttempts = 5, maximumFailedAttempts = 5)
        assertTrue(code.isExhausted)
        assertTrue(code.isExpired(10_000))
        assertEquals(4_000, code.remainingMilliseconds(6_000))
        assertEquals(0, code.remainingMilliseconds(20_000))
    }
}
