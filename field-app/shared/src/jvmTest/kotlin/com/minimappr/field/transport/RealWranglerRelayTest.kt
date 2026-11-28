package com.minimappr.field.transport

import kotlinx.coroutines.runBlocking
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * The same host + joiner flow against a real relay Worker, e.g. local
 * `wrangler dev` (plan "Local relay"):
 * `MINIMAPPR_RELAY_URL=http://127.0.0.1:8787 scripts/gradlew_local.sh :shared:jvmTest`.
 * Skipped (passes trivially) when the variable is unset, so CI and the
 * normal suite never need the network.
 */
class RealWranglerRelayTest {
    private val relayUrl: String? = System.getenv(RELAY_URL_ENVIRONMENT_VARIABLE)?.takeIf { it.isNotBlank() }

    @Test
    fun hostAndJoinerExchangeEnvelopesThroughTheRealWorker() = runBlocking {
        val url = relayUrl ?: return@runBlocking println("$RELAY_URL_ENVIRONMENT_VARIABLE unset: real-relay test skipped")
        RelaySessionHarness(RelayBaseUrl.parse(url)).use { harness ->
            harness.openHost()
            val code = harness.currentJoinCode()
            val rejected = assertFailsWith<RelaySessionEntryException> { harness.joinWithCode(wrongSecretFor(code)) }
            assertEquals(RelaySessionEntryFailure.JoinCodeRejectedByHost, rejected.failure)

            val joiner = harness.joinWithCode(code)
            val payload = byteArrayOf(5, 6, 7)
            joiner.transport.send(null, fieldFrameLanEnvelope(joiner.nodeId, harness.hostIdentity.nodeId, 1, payload), isBulkTraffic = false)
            awaitCondition("host gets the joiner's envelope via the Worker") { harness.hostListener.receivedPayloads().contains(payload.toList()) }
            assertTrue(harness.host.joinCodes.display.value!!.failedAttempts >= 1)
            harness.host.retireJoinCodeAndClose()
        }
    }

    private companion object {
        const val RELAY_URL_ENVIRONMENT_VARIABLE = "MINIMAPPR_RELAY_URL"
    }
}
