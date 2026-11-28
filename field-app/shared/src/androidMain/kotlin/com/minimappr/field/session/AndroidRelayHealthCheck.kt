package com.minimappr.field.session

import com.minimappr.field.FieldSessionConfiguration
import com.minimappr.field.session.entry.RelayHealthCheckOutcome
import com.minimappr.field.transport.createAndroidWebSocketHttpClient

/** [checkRelayHealth] on the OkHttp engine, so the app module needs no Ktor types. */
suspend fun checkRelayHealthOnAndroid(relayUrl: String, sessionConfiguration: FieldSessionConfiguration): RelayHealthCheckOutcome =
    checkRelayHealth(relayUrl) { createAndroidWebSocketHttpClient(sessionConfiguration) }
