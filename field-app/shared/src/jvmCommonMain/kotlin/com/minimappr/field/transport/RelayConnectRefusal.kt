package com.minimappr.field.transport

import io.ktor.client.HttpClient
import io.ktor.client.plugins.HttpSend
import io.ktor.client.plugins.plugin
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.http.content.OutgoingContent
import io.ktor.utils.io.InternalAPI
import io.ktor.utils.io.readRemaining
import kotlinx.coroutines.cancel
import kotlinx.io.readString
import java.io.IOException

/**
 * The relay answered a WebSocket upgrade with [httpStatusCode] and
 * [responseBody] instead of 101. Ktor's own handshake error carries the
 * status only in its message text and drops the body; this keeps both for
 * `FieldRelayLink.onConnectRefused`, which reads the Worker's typed refusal
 * reason from the body. An [IOException] so OkHttp's interceptor chain
 * reports it as a failed call instead of crashing its dispatcher thread.
 */
class RelayConnectRefusedException(val httpStatusCode: Int, val responseBody: String) :
    IOException("relay refused the connect: HTTP $httpStatusCode $responseBody")

/** Refusal bodies are a short JSON object; more than this is not one. */
const val MAXIMUM_RELAY_REFUSAL_BODY_BYTES = 4_096L

/** True for a response to a WebSocket upgrade request that did not switch protocols. */
fun isRefusedWebSocketUpgrade(upgradeRequestHeader: String?, httpStatusCode: Int): Boolean =
    upgradeRequestHeader.equals(WEBSOCKET_UPGRADE_TOKEN, ignoreCase = true) && httpStatusCode != HttpStatusCode.SwitchingProtocols.value

/**
 * The refusal behind [failure]: engines may wrap the exception an
 * interceptor threw (OkHttp's WebSocket failure path), so walk the causes.
 */
fun relayConnectRefusalIn(failure: Throwable): RelayConnectRefusedException? {
    val visited = mutableSetOf<Throwable>()
    var current: Throwable? = failure
    while (current != null && visited.add(current)) {
        if (current is RelayConnectRefusedException) return current
        current = current.cause
    }
    return null
}

/**
 * Engines that hand the refused upgrade's response to Ktor (CIO) get it
 * typed here. OkHttp fails the upgrade inside its own WebSocket client
 * first, so its factory adds an interceptor instead
 * (`createAndroidWebSocketHttpClient`). The body is read from the raw
 * channel: the WebSockets plugin's response transform would throw on a
 * non-101 status before any body conversion.
 */
@OptIn(InternalAPI::class)
internal fun HttpClient.throwTypedRelayConnectRefusals() {
    plugin(HttpSend).intercept { request ->
        val call = execute(request)
        val response = call.response
        val status = response.status.value
        // The WebSockets plugin puts the upgrade headers on its body content.
        val upgradeHeader = request.headers[HttpHeaders.Upgrade] ?: (request.body as? OutgoingContent)?.headers?.get(HttpHeaders.Upgrade)
        if (isRefusedWebSocketUpgrade(upgradeHeader, status)) {
            val body = try {
                response.rawContent.readRemaining(MAXIMUM_RELAY_REFUSAL_BODY_BYTES).readString()
            } finally {
                response.cancel()
            }
            throw RelayConnectRefusedException(status, body)
        }
        call
    }
}

private const val WEBSOCKET_UPGRADE_TOKEN = "websocket"
