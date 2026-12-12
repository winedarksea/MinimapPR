package com.minimappr.field.transport

import com.minimappr.field.FieldSessionConfiguration
import io.ktor.client.HttpClient
import io.ktor.client.engine.okhttp.OkHttp
import io.ktor.client.plugins.websocket.WebSockets
import io.ktor.http.HttpHeaders

/**
 * Android joiner client: OkHttp engine, because OkHttp accepts a
 * `Network.socketFactory` (needed later to pin traffic to a
 * LocalOnlyHotspot network that has no internet route).
 */
fun createAndroidWebSocketHttpClient(configuration: FieldSessionConfiguration): HttpClient = HttpClient(OkHttp) {
    install(WebSockets) { pingIntervalMillis = configuration.webSocketPingIntervalMilliseconds }
    engine {
        // OkHttp's WebSocket client drops a refused upgrade's status before
        // Ktor sees it; read it here so the relay's 429 stays typed.
        addInterceptor { chain ->
            val request = chain.request()
            val response = chain.proceed(request)
            if (isRefusedWebSocketUpgrade(request.header(HttpHeaders.Upgrade), response.code)) {
                val body = response.use { it.peekBody(MAXIMUM_RELAY_REFUSAL_BODY_BYTES).string() }
                throw RelayConnectRefusedException(response.code, body)
            }
            response
        }
    }
}
