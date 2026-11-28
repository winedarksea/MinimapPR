package com.minimappr.field.session

import com.minimappr.field.session.entry.HostJoinCodeDisplay
import com.minimappr.field.session.entry.SessionEntryFailure
import com.minimappr.field.transport.RelayHostJoinCodeDisplay
import com.minimappr.field.transport.RelayHostSession
import com.minimappr.field.transport.RelaySessionEntryException
import com.minimappr.field.transport.RelaySessionEntryFailure
import com.minimappr.field.transport.RelayTransportState

/**
 * Why a session start failed, as the Start flow and `SESSION_ENTRY` name it.
 * Platform-specific failures (audio start) are mapped by the runner first.
 */
fun Throwable.toSessionEntryFailure(): SessionEntryFailure = when (this) {
    is SessionEntryFailedException -> failure
    is RelaySessionEntryException -> failure.toSessionEntryFailure()
    else -> SessionEntryFailure.Unexpected(message ?: toString())
}

fun RelaySessionEntryFailure.toSessionEntryFailure(): SessionEntryFailure = when (this) {
    is RelaySessionEntryFailure.JoinCodeMalformed -> SessionEntryFailure.JoinCodeMalformed
    // The relay knows no such lookup: to the user that is a mistyped code, same as a refused secret.
    RelaySessionEntryFailure.JoinCodeUnknown -> SessionEntryFailure.WrongJoinCode(remainingAttempts = null)
    RelaySessionEntryFailure.JoinCodeRejectedByHost -> SessionEntryFailure.WrongJoinCode(remainingAttempts = null)
    RelaySessionEntryFailure.JoinCodeExpired -> SessionEntryFailure.JoinCodeExpired
    RelaySessionEntryFailure.JoinCodeResolveBudgetSpent -> SessionEntryFailure.JoinCodeExhausted
    is RelaySessionEntryFailure.JoinCodeExchangeTimedOut -> SessionEntryFailure.HostUnreachable(description)
    is RelaySessionEntryFailure.RelayUnreachable -> SessionEntryFailure.RelayUnreachable(detail)
    is RelaySessionEntryFailure.RelayRefused -> SessionEntryFailure.RelayUnreachable(description)
}

fun RelayHostJoinCodeDisplay.toHostJoinCodeDisplay(): HostJoinCodeDisplay = HostJoinCodeDisplay(
    displayText = displayText,
    expiresAtUnixMs = expiresAtUnixMilliseconds,
    failedAttempts = failedAttempts,
    maximumFailedAttempts = maximumFailedAttempts,
)

/** The relay host's join code and socket for [runningSessionEntryState]. */
fun relayHostEntryFacts(hosted: RelayHostSession, relayState: RelayTransportState = hosted.transport.state.value): RelayHostEntryFacts =
    RelayHostEntryFacts(hosted.joinCodes.display.value?.toHostJoinCodeDisplay(), relayConnected = relayState.socketWelcomed)
