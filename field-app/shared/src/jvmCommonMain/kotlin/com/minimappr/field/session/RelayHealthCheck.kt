package com.minimappr.field.session

import com.minimappr.field.session.entry.RelayHealthCheckOutcome
import com.minimappr.field.transport.RelayBaseUrl
import com.minimappr.field.transport.RelayHttpApiClient
import io.ktor.client.HttpClient

/**
 * Cellular pre-flight: `GET /v1/health` through the same HTTP engine the
 * relay WebSocket uses. The caller (FieldNetworkPreflightProbe) applies the
 * timeout and the re-check cadence.
 */
suspend fun checkRelayHealth(relayUrl: String, httpClientFactory: () -> HttpClient): RelayHealthCheckOutcome {
    val baseUrl = RelayBaseUrl.parseOrNull(relayUrl)
        ?: return RelayHealthCheckOutcome.Unreachable("relay address '$relayUrl' is not http(s)://host[:port]")
    val httpClient = httpClientFactory()
    return try {
        if (RelayHttpApiClient(baseUrl, httpClient).isHealthy()) {
            RelayHealthCheckOutcome.Healthy
        } else {
            RelayHealthCheckOutcome.Unreachable("relay health check failed at $baseUrl")
        }
    } finally {
        httpClient.close()
    }
}
