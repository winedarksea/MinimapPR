package com.minimappr.field.transport

import com.minimappr.field.ffi.FieldFfiException
import com.minimappr.field.ffi.FieldIssuedJoinCodeLookup
import com.minimappr.field.ffi.FieldRelayHttpRequest
import com.minimappr.field.ffi.FieldRelaySessionRegistration
import com.minimappr.field.ffi.FieldResolvedJoinCode
import com.minimappr.field.ffi.normalizeTypedJoinCode
import com.minimappr.field.ffi.relayCreateSessionRequest
import com.minimappr.field.ffi.relayHealthRequest
import com.minimappr.field.ffi.relayIssueJoinCodeRequest
import com.minimappr.field.ffi.relayParseCreateSessionResponse
import com.minimappr.field.ffi.relayParseIssuedJoinCodeResponse
import com.minimappr.field.ffi.relayParseResolveJoinCodeResponse
import com.minimappr.field.ffi.relayResolveJoinCodeRequest
import com.minimappr.field.ffi.relayRevokeJoinCodeRequest
import io.ktor.client.HttpClient
import io.ktor.client.request.header
import io.ktor.client.request.request
import io.ktor.client.request.setBody
import io.ktor.client.statement.bodyAsText
import io.ktor.http.ContentType
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpMethod
import io.ktor.http.content.TextContent
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.withTimeout
import kotlin.coroutines.cancellation.CancellationException

/** One relay HTTP exchange as the FFI parse functions take it. */
data class RelayHttpResponse(val statusCode: Int, val body: String)

/**
 * Executes the relay Worker requests that Rust builds
 * (`FieldRelayHttpRequest`) and hands `(status, body)` back to the Rust
 * parsers, so the wire bodies have one definition (`relay_http_bodies.rs`).
 * Kotlin only maps transport errors and the documented join statuses onto
 * [RelaySessionEntryFailure].
 *
 * The [httpClient] is borrowed, not owned: callers pass the same
 * engine-specific client the WebSocket uses (OkHttp on Android, CIO on the
 * host JVM) and close it themselves.
 */
class RelayHttpApiClient(
    private val baseUrl: RelayBaseUrl,
    private val httpClient: HttpClient,
    private val configuration: RelayTransportConfiguration = RelayTransportConfiguration(),
) {
    /** Cellular pre-flight: true when `GET /v1/health` answers 2xx. */
    suspend fun isHealthy(): Boolean = runCatching { execute(relayHealthRequest()) }
        .map { it.statusCode in HTTP_SUCCESS_STATUS_RANGE }
        .getOrElse { failure -> if (failure is CancellationException) throw failure else false }

    /** Host: registers the session id and (optionally) issues its first join code lookup. */
    suspend fun createSession(sessionId: ByteArray, issueJoinCode: Boolean): FieldRelaySessionRegistration {
        val response = execute(relayCreateSessionRequest(sessionId, issueJoinCode))
        return parseOrRefuse(response) { relayParseCreateSessionResponse(it.statusCode.toUShort(), it.body) }
    }

    suspend fun issueJoinCode(relaySessionName: String, hostToken: String): FieldIssuedJoinCodeLookup {
        val response = execute(relayIssueJoinCodeRequest(relaySessionName, hostToken))
        return parseOrRefuse(response) { relayParseIssuedJoinCodeResponse(it.statusCode.toUShort(), it.body) }
    }

    /**
     * Retires a lookup code at the Worker so no new phone can resolve it.
     * An already-gone code (404) counts as revoked.
     */
    suspend fun revokeJoinCode(lookupCode: String, hostToken: String) {
        val response = execute(relayRevokeJoinCodeRequest(lookupCode, hostToken))
        if (response.statusCode in HTTP_SUCCESS_STATUS_RANGE || response.statusCode == HTTP_STATUS_NOT_FOUND) return
        throw RelaySessionEntryException(RelaySessionEntryFailure.RelayRefused(response.statusCode, response.body))
    }

    /**
     * Joiner: sends only the lookup half of [typedJoinCode]; the secret half
     * stays with the caller for `FieldRelayLink.newJoiner`.
     */
    suspend fun resolveJoinCode(typedJoinCode: String): FieldResolvedJoinCode {
        val request = try {
            normalizeTypedJoinCode(typedJoinCode)
            relayResolveJoinCodeRequest(typedJoinCode)
        } catch (malformed: FieldFfiException) {
            throw RelaySessionEntryException(RelaySessionEntryFailure.JoinCodeMalformed(malformed.detailText()), malformed)
        }
        val response = execute(request)
        JOIN_STATUS_FAILURES[response.statusCode]?.let { throw RelaySessionEntryException(it) }
        return parseOrRefuse(response) { relayParseResolveJoinCodeResponse(it.statusCode.toUShort(), it.body) }
    }

    /** Sends one Rust-built request; transport failures become [RelaySessionEntryFailure.RelayUnreachable]. */
    suspend fun execute(request: FieldRelayHttpRequest): RelayHttpResponse = try {
        withTimeout(configuration.httpRequestTimeoutMilliseconds) {
            val response = httpClient.request(baseUrl.httpUrl(request.path)) {
                method = HttpMethod.parse(request.method)
                request.bearerToken?.let { header(HttpHeaders.Authorization, "$BEARER_PREFIX$it") }
                request.jsonBody?.let { setBody(TextContent(it, ContentType.Application.Json)) }
            }
            RelayHttpResponse(response.status.value, response.bodyAsText())
        }
    } catch (timedOut: TimeoutCancellationException) {
        throw RelaySessionEntryException(
            RelaySessionEntryFailure.RelayUnreachable("no answer within ${configuration.httpRequestTimeoutMilliseconds} ms"), timedOut,
        )
    } catch (cancelled: CancellationException) {
        throw cancelled
    } catch (failure: Exception) {
        throw RelaySessionEntryException(
            RelaySessionEntryFailure.RelayUnreachable(failure.message ?: failure::class.simpleName.orEmpty()), failure,
        )
    }

    private inline fun <T> parseOrRefuse(response: RelayHttpResponse, parse: (RelayHttpResponse) -> T): T = try {
        parse(response)
    } catch (refused: FieldFfiException) {
        throw RelaySessionEntryException(RelaySessionEntryFailure.RelayRefused(response.statusCode, refused.detailText()), refused)
    }

    private companion object {
        val HTTP_SUCCESS_STATUS_RANGE = 200 until 300
        const val HTTP_STATUS_NOT_FOUND = 404
        const val HTTP_STATUS_GONE = 410
        const val HTTP_STATUS_TOO_MANY_REQUESTS = 429
        const val BEARER_PREFIX = "Bearer "

        /** `POST /v1/join` statuses documented by the Worker (`http_routes.rs::resolve_join_code`). */
        val JOIN_STATUS_FAILURES: Map<Int, RelaySessionEntryFailure> = mapOf(
            HTTP_STATUS_NOT_FOUND to RelaySessionEntryFailure.JoinCodeUnknown,
            HTTP_STATUS_GONE to RelaySessionEntryFailure.JoinCodeExpired,
            HTTP_STATUS_TOO_MANY_REQUESTS to RelaySessionEntryFailure.JoinCodeResolveBudgetSpent,
        )
    }
}

/** The `detail` of any FFI error, without UniFFI's "detail=" prefix. */
internal fun FieldFfiException.detailText(): String = when (this) {
    is FieldFfiException.InvalidArgument -> detail
    is FieldFfiException.RelayLink -> detail
    is FieldFfiException.ProtocolFrame -> detail
    is FieldFfiException.ClipCodec -> detail
    is FieldFfiException.NotInSession -> detail
}
