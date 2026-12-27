package com.minimappr.field.transport

import com.minimappr.field.FieldSessionConfiguration
import com.minimappr.field.session.FieldSessionIdentity
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel

/** A joiner phone's relay side: its node id, transport and recorded deliveries. */
class RelayTestJoiner(val nodeId: UInt, val transport: KtorRelaySessionTransport, val listener: RecordingTransportListener)

/**
 * Host + joiners through a relay at [baseUrl] (the in-process fake, or a
 * real `wrangler dev` when `MINIMAPPR_RELAY_URL` is set), using the same
 * opener the app will.
 */
class RelaySessionHarness(baseUrl: RelayBaseUrl, configuration: RelayTransportConfiguration = TEST_RELAY_CONFIGURATION) : AutoCloseable {
    val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val sessionConfiguration = FieldSessionConfiguration()
    val opener = RelaySessionOpener(baseUrl, { createJvmWebSocketHttpClient(sessionConfiguration) }, scope, configuration)
    val hostIdentity = FieldSessionIdentity.newHost()
    val hostListener = RecordingTransportListener()
    private val joiners = mutableListOf<RelayTestJoiner>()
    lateinit var host: RelayHostSession
        private set

    suspend fun openHost(): RelayHostSession {
        host = opener.openHost(hostIdentity.nodeId, hostIdentity.sessionId)
        host.transport.start(hostListener)
        return host
    }

    fun currentJoinCode(): String = checkNotNull(host.joinCodes.display.value) { "host has no join code" }.displayText

    /** Resolve → open; the caller connects and attaches the listener. */
    suspend fun openJoinerWithoutListener(typedJoinCode: String): RelayTestJoiner {
        val resolved = opener.resolveJoinCode(typedJoinCode)
        val identity = FieldSessionIdentity.newJoiner(resolved.fieldSessionId)
        val transport = opener.openJoiner(identity.nodeId, resolved, typedJoinCode)
        val joiner = RelayTestJoiner(identity.nodeId, transport, RecordingTransportListener())
        joiners += joiner
        return joiner
    }

    /** Resolve → open → connect → admission, as the joiner runner will; throws on any entry failure. */
    suspend fun joinWithCode(typedJoinCode: String): RelayTestJoiner {
        val joiner = openJoinerWithoutListener(typedJoinCode)
        joiner.transport.connect()
        joiner.transport.awaitJoinerAdmission()
        joiner.transport.start(joiner.listener)
        return joiner
    }

    override fun close() {
        joiners.forEach { it.transport.close() }
        if (::host.isInitialized) host.close()
        scope.cancel()
    }

    companion object {
        val TEST_RELAY_CONFIGURATION = RelayTransportConfiguration(joinerAdmissionTimeoutMilliseconds = 10_000)
    }
}
