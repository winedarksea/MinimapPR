package com.minimappr.field.transport

import io.ktor.client.HttpClient
import io.ktor.client.plugins.HttpSend
import io.ktor.client.plugins.plugin
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.http.content.OutgoingContent
import java.io.IOException

/**
 * The relay answered a WebSocket upgrade with [httpStatusCode] instead of
 * 101. Ktor's own handshake error carries the status only in its message
 * text; this keeps it typed for `FieldRelayLink.onConnectRefused`.
 * An [IOException] so OkHttp's interceptor chain reports it as a failed
 * call instead of crashing its dispatcher thread.
 */
class RelayConnectRefusedException(val httpStatusCode: Int) : IOException("relay refused the connect: HTTP $httpStatusCode")

/** True for a response to a WebSocket upgrade request that did not switch protocols. */
fun isRefusedWebSocketUpgrade(upgradeRequestHeader: String?, httpStatusCode: Int): Boolean =
    upgradeRequestHeader.equals(WEBSOCKET_UPGRADE_TOKEN, ignoreCase = true) && httpStatusCode != HttpStatusCode.SwitchingProtocols.value

/**
 * Engines that hand the refused upgrade's response to Ktor (CIO) get it
 * typed here. OkHttp fails the upgrade inside its own WebSocket client
 * first, so its factory adds an interceptor instead
 * (`createAndroidWebSocketHttpClient`).
 */
internal fun HttpClient.throwTypedRelayConnectRefusals() {
    plugin(HttpSend).intercept { request ->
        val call = execute(request)
        val status = call.response.status.value
        // The WebSockets plugin puts the upgrade headers on its body content.
        val upgradeHeader = request.headers[HttpHeaders.Upgrade] ?: (request.body as? OutgoingContent)?.headers?.get(HttpHeaders.Upgrade)
        if (isRefusedWebSocketUpgrade(upgradeHeader, status)) throw RelayConnectRefusedException(status)
        call
    }
}

private const val WEBSOCKET_UPGRADE_TOKEN = "websocket"
