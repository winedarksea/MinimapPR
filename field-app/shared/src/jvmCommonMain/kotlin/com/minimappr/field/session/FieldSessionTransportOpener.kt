package com.minimappr.field.session

import com.minimappr.field.FieldSessionConfiguration
import com.minimappr.field.session.entry.SessionEntryFailure
import com.minimappr.field.session.entry.SessionEntryPreparationStep
import com.minimappr.field.session.entry.SessionTransportKind
import com.minimappr.field.transport.FieldSessionTransport
import com.minimappr.field.transport.KtorHostWebSocketServer
import com.minimappr.field.transport.KtorJoinerWebSocketClient
import com.minimappr.field.transport.KtorRelaySessionTransport
import com.minimappr.field.transport.RelayBaseUrl
import com.minimappr.field.transport.RelayHostSession
import com.minimappr.field.transport.RelaySessionOpener
import com.minimappr.field.transport.RelayTransportConfiguration
import com.minimappr.field.transport.parseHostAndPort
import io.ktor.client.HttpClient
import kotlinx.coroutines.CoroutineScope

/** A LAN host found without a typed address (NSD). */
data class DiscoveredLanHostAddress(val hostAndPort: String, val sessionIdHex: String?)

/**
 * Who this phone is in the session and the transport its controller gets.
 * [relayHost] is set only for a relay host (its join code and HTTP client).
 * Closing it releases whatever was opened; the controller takes ownership
 * of [transport] once built.
 */
class OpenedSessionTransport(
    val identity: FieldSessionIdentity,
    val transport: FieldSessionTransport?,
    val relayHost: RelayHostSession?,
    /** Set only for a Wi-Fi joiner, whose [transport] keeps trying for ever: what to say when nobody answers. */
    val noAnswerFromLanHost: SessionEntryFailure.NoHostAtAddress? = null,
) : AutoCloseable {
    override fun close() {
        relayHost?.close() ?: transport?.close()
    }
}

/**
 * Picks LAN or relay for a launch and gets through every network step that
 * can fail before audio starts. A relay joiner completes the whole code
 * exchange here (resolve → open → connect → host admission), so a wrong
 * code throws a typed failure before the runner opens the microphone.
 * LAN joins only build the client: the WebSocket connects (and retries)
 * once the controller starts it, and [requireFirstAnswerFromLanHost] ends a
 * join nobody answers.
 */
class FieldSessionTransportOpener(
    private val sessionConfiguration: FieldSessionConfiguration,
    private val httpClientFactory: () -> HttpClient,
    private val scope: CoroutineScope,
    private val discoverLanHost: suspend () -> DiscoveredLanHostAddress,
    private val onPreparationStep: (SessionEntryPreparationStep, SessionTransportKind?) -> Unit = { _, _ -> },
    private val relayConfiguration: RelayTransportConfiguration = RelayTransportConfiguration(),
    private val diagnosticLog: (String) -> Unit = {},
) {
    suspend fun open(parameters: SessionLaunchParameters): OpenedSessionTransport = when (parameters.role) {
        SessionLaunchRole.SOLO_CAPTURE -> OpenedSessionTransport(FieldSessionIdentity.newHost(), transport = null, relayHost = null)
        SessionLaunchRole.HOST -> when (parameters.transport) {
            SessionTransportKind.LOCAL_WIFI -> openLanHost()
            SessionTransportKind.CLOUD_RELAY -> openRelayHost(relayOpener(parameters))
        }
        SessionLaunchRole.JOIN -> when (parameters.transport) {
            SessionTransportKind.LOCAL_WIFI -> openLanJoiner(parameters)
            SessionTransportKind.CLOUD_RELAY -> openRelayJoiner(relayOpener(parameters), parameters.typedJoinCode)
        }
    }

    private fun openLanHost(): OpenedSessionTransport {
        onPreparationStep(SessionEntryPreparationStep.OPENING_LOCAL_SERVER, SessionTransportKind.LOCAL_WIFI)
        val identity = FieldSessionIdentity.newHost()
        val server = KtorHostWebSocketServer(identity.nodeId, identity.sessionId, sessionConfiguration, diagnosticLog = diagnosticLog)
        return OpenedSessionTransport(identity, server, relayHost = null)
    }

    private suspend fun openLanJoiner(parameters: SessionLaunchParameters): OpenedSessionTransport {
        val target = parameters.hostAddress?.let { DiscoveredLanHostAddress(it, parameters.expectedSessionIdHex) } ?: run {
            onPreparationStep(SessionEntryPreparationStep.SEARCHING_FOR_HOST, SessionTransportKind.LOCAL_WIFI)
            discoverLanHost()
        }
        onPreparationStep(SessionEntryPreparationStep.CONNECTING_TO_HOST, SessionTransportKind.LOCAL_WIFI)
        val (hostName, port) = parseHostAndPort(target.hostAndPort, sessionConfiguration.hostListenPort)
            ?: throw SessionEntryFailedException(SessionEntryFailure.HostUnreachable("host address '${target.hostAndPort}' is not ip:port"))
        val identity = FieldSessionIdentity.newJoiner(parseSessionIdHex(target.sessionIdHex))
        val client = KtorJoinerWebSocketClient(hostName, port, sessionConfiguration, httpClientFactory, scope, diagnosticLog = diagnosticLog)
        val addressWasTyped = parameters.hostAddress != null && parameters.expectedSessionIdHex == null
        val noAnswer = SessionEntryFailure.NoHostAtAddress("$hostName:$port", addressWasTyped)
        return OpenedSessionTransport(identity, client, relayHost = null, noAnswerFromLanHost = noAnswer)
    }

    private suspend fun openRelayHost(opener: RelaySessionOpener): OpenedSessionTransport {
        onPreparationStep(SessionEntryPreparationStep.REGISTERING_WITH_RELAY, SessionTransportKind.CLOUD_RELAY)
        val identity = FieldSessionIdentity.newHost()
        val hosted = opener.openHost(identity.nodeId, identity.sessionId)
        return OpenedSessionTransport(identity, hosted.transport, hosted)
    }

    private suspend fun openRelayJoiner(opener: RelaySessionOpener, typedJoinCode: String?): OpenedSessionTransport {
        val code = typedJoinCode?.takeIf { it.isNotBlank() } ?: throw SessionEntryFailedException(SessionEntryFailure.JoinCodeMalformed)
        onPreparationStep(SessionEntryPreparationStep.RESOLVING_JOIN_CODE, SessionTransportKind.CLOUD_RELAY)
        val resolved = opener.resolveJoinCode(code)
        val identity = FieldSessionIdentity.newJoiner(resolved.fieldSessionId)
        onPreparationStep(SessionEntryPreparationStep.EXCHANGING_JOIN_CODE_KEYS, SessionTransportKind.CLOUD_RELAY)
        val transport: KtorRelaySessionTransport = opener.openJoiner(identity.nodeId, resolved, code)
        try {
            transport.connect()
            transport.awaitJoinerAdmission()
        } catch (failure: Throwable) {
            transport.close()
            throw failure
        }
        return OpenedSessionTransport(identity, transport, relayHost = null)
    }

    private fun relayOpener(parameters: SessionLaunchParameters): RelaySessionOpener {
        val relayUrlText = parameters.relayUrl?.takeIf { it.isNotBlank() }
            ?: throw SessionEntryFailedException(SessionEntryFailure.RelayNotConfigured)
        val baseUrl = RelayBaseUrl.parseOrNull(relayUrlText)
            ?: throw SessionEntryFailedException(SessionEntryFailure.Unexpected("relay_url '$relayUrlText' is not http(s)://host[:port]"))
        return RelaySessionOpener(baseUrl, httpClientFactory, scope, relayConfiguration, diagnosticLog = diagnosticLog)
    }
}
