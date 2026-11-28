package com.minimappr.field.transport

import com.minimappr.field.ffi.FieldIssuedJoinCodeLookup
import com.minimappr.field.ffi.FieldRelayLink
import com.minimappr.field.ffi.FieldRelayLinkEvent
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

/**
 * The host's join code: the Worker issues the lookup half over HTTP, the
 * link pairs it with a fresh secret (`host_install_join_code`), and this
 * keeps [display] current with wrong attempts and exhaustion.
 *
 * Exhaustion and expiry are NOT reissued automatically: an automatic new
 * code would hand a guesser a fresh attempt budget forever. The host taps
 * "new code" ([reissue]), which revokes the old lookup at the Worker first
 * so no new phone can resolve it.
 */
class RelayHostJoinCodeController(
    private val apiClient: RelayHttpApiClient,
    private val relaySessionName: String,
    private val hostToken: String,
    private val link: FieldRelayLink,
    linkEvents: SharedFlow<FieldRelayLinkEvent>,
    scope: CoroutineScope,
) {
    private val mutableDisplay = MutableStateFlow<RelayHostJoinCodeDisplay?>(null)
    private val reissueMutex = Mutex()

    /** Null until the first code is installed. */
    val display: StateFlow<RelayHostJoinCodeDisplay?> = mutableDisplay.asStateFlow()

    // UNDISPATCHED: subscribed before the constructor returns, so no attempt event is missed.
    private val eventCollector: Job = scope.launch(start = CoroutineStart.UNDISPATCHED) {
        linkEvents.collect(::applyLinkEvent)
    }

    /** Installs a Worker-issued lookup (from `createSession` or [reissue]) and shows its code. */
    fun install(issued: FieldIssuedJoinCodeLookup): RelayHostJoinCodeDisplay {
        val installed = link.hostInstallJoinCode(issued.lookupCode, issued.expiresAtUnixMs)
        val shown = RelayHostJoinCodeDisplay(
            displayText = installed.displayText,
            lookupCode = installed.lookupCode,
            expiresAtUnixMilliseconds = installed.expiresAtUnixMs.toLong(),
            failedAttempts = 0,
            maximumFailedAttempts = installed.maximumFailedAttempts.toInt(),
        )
        mutableDisplay.value = shown
        return shown
    }

    /**
     * "New code": revoke the current lookup, issue another, install it.
     * Throws [RelaySessionEntryException] when the relay cannot be reached;
     * the old code then stays shown (and stays valid at the link).
     */
    suspend fun reissue(): RelayHostJoinCodeDisplay = reissueMutex.withLock {
        mutableDisplay.value?.let { apiClient.revokeJoinCode(it.lookupCode, hostToken) }
        install(apiClient.issueJoinCode(relaySessionName, hostToken))
    }

    /** Session end: stop listening and retire the code at the Worker (best effort is the caller's call). */
    suspend fun retire() {
        eventCollector.cancel()
        mutableDisplay.value?.let { apiClient.revokeJoinCode(it.lookupCode, hostToken) }
        mutableDisplay.value = null
    }

    private fun applyLinkEvent(event: FieldRelayLinkEvent) {
        when (event) {
            is FieldRelayLinkEvent.HostJoinAttemptFailed -> mutableDisplay.update {
                it?.copy(failedAttempts = event.failedAttempts.toInt(), maximumFailedAttempts = event.maximumFailedAttempts.toInt())
            }
            FieldRelayLinkEvent.HostJoinCodeExhausted -> mutableDisplay.update { it?.copy(exhausted = true) }
            else -> Unit
        }
    }
}
