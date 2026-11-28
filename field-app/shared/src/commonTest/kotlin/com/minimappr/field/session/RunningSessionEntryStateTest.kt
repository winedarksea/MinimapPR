package com.minimappr.field.session

import com.minimappr.field.session.entry.HostJoinCodeDisplay
import com.minimappr.field.session.entry.SessionEntryPreparationStep
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.session.entry.SessionTransportKind
import com.minimappr.field.session.entry.toSessionEntryDumpsysLine
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** Entry state of a running session, and the SESSION_ENTRY line the bench scripts read from it. */
class RunningSessionEntryStateTest {
    private val noPictureYet = FieldSessionStatus()
    private val joinCode = HostJoinCodeDisplay("ABCD-123456", expiresAtUnixMs = 1_795_790_867_000, failedAttempts = 1, maximumFailedAttempts = 5)

    @Test
    fun lanHostIsHostingWifiWithItsJoinAddresses() {
        val state = runningSessionEntryState(SessionLaunchRole.HOST, SessionTransportKind.LOCAL_WIFI, noPictureYet, listOf("192.168.1.30:47480"), null)
        assertEquals(SessionEntryState.HostingWifi(listOf("192.168.1.30:47480"), memberCount = 1), state)
        assertTrue(state.toSessionEntryDumpsysLine().startsWith("""SESSION_ENTRY {"transport":"lan","state":"hosting_wifi","""))
    }

    @Test
    fun relayHostShowsItsCodeOnlyOnceIssued() {
        val issuing = runningSessionEntryState(
            SessionLaunchRole.HOST, SessionTransportKind.CLOUD_RELAY, noPictureYet, emptyList(), RelayHostEntryFacts(null, relayConnected = false),
        )
        assertEquals(SessionEntryState.Preparing(SessionEntryPreparationStep.ISSUING_JOIN_CODE, SessionTransportKind.CLOUD_RELAY), issuing)
        val hosting = runningSessionEntryState(
            SessionLaunchRole.HOST, SessionTransportKind.CLOUD_RELAY, noPictureYet, emptyList(), RelayHostEntryFacts(joinCode, relayConnected = true),
        )
        assertEquals(
            """SESSION_ENTRY {"transport":"relay","state":"hosting_cellular","join_code":"ABCD-123456",""" +
                """"join_code_expires_at_unix_ms":1795790867000,"member_count":1,"failed_attempts":1,"maximum_failed_attempts":5,""" +
                """"relay_connected":true,"failure_reason":null""",
            hosting.toSessionEntryDumpsysLine().substringBefore(""","failure_detail""""),
        )
    }

    @Test
    fun joinerConnectsUntilJoinedAndSoloHasNoEntry() {
        val joiner = runningSessionEntryState(SessionLaunchRole.JOIN, SessionTransportKind.CLOUD_RELAY, noPictureYet, emptyList(), null)
        assertEquals(SessionEntryState.Preparing(SessionEntryPreparationStep.CONNECTING_TO_HOST, SessionTransportKind.CLOUD_RELAY), joiner)
        assertEquals(
            SessionEntryState.Idle,
            runningSessionEntryState(SessionLaunchRole.SOLO_CAPTURE, SessionTransportKind.LOCAL_WIFI, noPictureYet, emptyList(), null),
        )
    }
}
