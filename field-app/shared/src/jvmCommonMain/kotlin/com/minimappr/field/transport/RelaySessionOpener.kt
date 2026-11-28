package com.minimappr.field.transport

import com.minimappr.field.ffi.FieldFfiException
import com.minimappr.field.ffi.FieldRelayLink
import com.minimappr.field.ffi.FieldRelayLinkTuning
import com.minimappr.field.ffi.FieldResolvedJoinCode
import com.minimappr.field.ffi.defaultFieldRelayLinkTuning
import io.ktor.client.HttpClient
import kotlinx.coroutines.CoroutineScope

/**
 * A hosted relay session: the transport for the session controller plus
 * the join code the host shows. [close] ends both and releases the HTTP
 * client used for code reissue.
 */
class RelayHostSession internal constructor(
    val relaySessionName: String,
    val transport: KtorRelaySessionTransport,
    val joinCodes: RelayHostJoinCodeController,
    private val apiHttpClient: HttpClient,
) : AutoCloseable {
    /** Revokes the join code at the Worker before closing, so it cannot be resolved later. */
    suspend fun retireJoinCodeAndClose() {
        runCatching { joinCodes.retire() }
        close()
    }

    override fun close() {
        transport.close()
        apiHttpClient.close()
    }
}

/**
 * The two entry flows of a cloud session, in the order R1's
 * `FieldRelayLink` needs them (docs/field_mode_progress/app_usable_r1.md):
 *
 * Host: create session at the Worker → `newHost` (mints the session key)
 * → install the first join code → the caller [KtorRelaySessionTransport.start]s
 * the transport with its controller; joiners are admitted by code inside Rust.
 *
 * Joiner: [resolveJoinCode] (lookup half only) → the caller builds its
 * identity/device with `fieldSessionId` → [openJoiner] → [KtorRelaySessionTransport.connect]
 * → [KtorRelaySessionTransport.awaitJoinerAdmission] (a wrong code throws
 * [RelaySessionEntryFailure.JoinCodeRejectedByHost] here, before audio).
 *
 * `initialSenderSequence` must exceed anything this node id sent earlier in
 * the session; wall-clock ms satisfies that without persisting a counter.
 */
class RelaySessionOpener(
    private val baseUrl: RelayBaseUrl,
    private val httpClientFactory: () -> HttpClient,
    private val scope: CoroutineScope,
    private val configuration: RelayTransportConfiguration = RelayTransportConfiguration(),
    private val linkTuning: FieldRelayLinkTuning = defaultFieldRelayLinkTuning(),
    private val wallClockMilliseconds: () -> Long = System::currentTimeMillis,
    private val diagnosticLog: (String) -> Unit = {},
) {
    suspend fun openHost(localNodeId: UInt, sessionId: ByteArray): RelayHostSession {
        val apiHttpClient = httpClientFactory()
        try {
            val apiClient = RelayHttpApiClient(baseUrl, apiHttpClient, configuration)
            val registration = apiClient.createSession(sessionId, issueJoinCode = true)
            val link = FieldRelayLink.newHost(localNodeId, sessionId, linkTuning, wallClockMilliseconds().toULong())
            val transport = newTransport(link, registration.relaySessionName, registration.hostToken)
            val joinCodes = RelayHostJoinCodeController(
                apiClient, registration.relaySessionName, registration.hostToken, link, transport.linkEvents, scope,
            )
            joinCodes.install(registration.joinCode ?: apiClient.issueJoinCode(registration.relaySessionName, registration.hostToken))
            return RelayHostSession(registration.relaySessionName, transport, joinCodes, apiHttpClient)
        } catch (failure: Throwable) {
            apiHttpClient.close()
            throw failure
        }
    }

    /** Joiner step 1: what session the typed code belongs to (no secret leaves the phone). */
    suspend fun resolveJoinCode(typedJoinCode: String): FieldResolvedJoinCode {
        val apiHttpClient = httpClientFactory()
        try {
            return RelayHttpApiClient(baseUrl, apiHttpClient, configuration).resolveJoinCode(typedJoinCode)
        } finally {
            apiHttpClient.close()
        }
    }

    /** Joiner step 2: the transport for `localNodeId` (minted for `resolved.fieldSessionId`). Not yet connected. */
    fun openJoiner(localNodeId: UInt, resolved: FieldResolvedJoinCode, typedJoinCode: String): KtorRelaySessionTransport {
        val link = try {
            FieldRelayLink.newJoiner(localNodeId, resolved.fieldSessionId, typedJoinCode, linkTuning, wallClockMilliseconds().toULong())
        } catch (malformed: FieldFfiException) {
            throw RelaySessionEntryException(RelaySessionEntryFailure.JoinCodeMalformed(malformed.detailText()), malformed)
        }
        return newTransport(link, resolved.relaySessionName, resolved.roleToken)
    }

    private fun newTransport(link: FieldRelayLink, relaySessionName: String, roleToken: String) =
        KtorRelaySessionTransport(link, baseUrl, relaySessionName, roleToken, httpClientFactory, scope, configuration, diagnosticLog)
}
