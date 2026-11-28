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
 * "new code" ([reissue]), which issues and installs the new code first and
 * then revokes the old lookup at the Worker, so a failed issue never leaves
 * a revoked code on screen.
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
     * "New code": issue another lookup, install it, then revoke the old one.
     * Throws [RelaySessionEntryException] when the relay cannot issue; the
     * old code then stays shown and valid at both the Worker and the link.
     * Issuing before revoking matters: revoke-first left a code on screen
     * that the Worker no longer resolved whenever the issue then failed.
     * A failed revoke is not an error: the new code is already the only one
     * the link accepts, and the old lookup lapses at its expiry.
     */
    suspend fun reissue(): RelayHostJoinCodeDisplay = reissueMutex.withLock {
        val previous = mutableDisplay.value
        val issued = apiClient.issueJoinCode(relaySessionName, hostToken)
        val shown = install(issued)
        if (previous != null) {
            try {
                apiClient.revokeJoinCode(previous.lookupCode, hostToken)
            } catch (revokeFailure: RelaySessionEntryException) {
                // Old lookup lingers at the Worker until expiry; its secret no longer matches the link.
            }
        }
        shown
    }

    /** Session end: stop listening and retire the code at the Worker (best effort is the caller's call). */
    suspend fun retire() {
        eventCollector.cancel()
        mutableDisplay.value?.let { apiClient.revokeJoinCode(it.lookupCode, hostToken) }
        mutableDisplay.value = null
    }

    /**
     * Counts are re-read from the link rather than taken from the event: an
     * event still buffered for a code that [reissue] has since replaced must
     * not paint the old code's attempts or exhaustion onto the new one.
     */
    private fun applyLinkEvent(event: FieldRelayLinkEvent) {
        val attemptCountChanged = event is FieldRelayLinkEvent.HostJoinAttemptFailed || event == FieldRelayLinkEvent.HostJoinCodeExhausted
        if (!attemptCountChanged) return
        val status = link.status()
        mutableDisplay.update { shown ->
            if (shown == null || shown.lookupCode != status.joinCodeLookup) {
                shown
            } else {
                shown.copy(failedAttempts = status.joinCodeFailedAttempts.toInt(), exhausted = status.joinCodeExhausted)
            }
        }
    }
}
