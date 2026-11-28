package com.minimappr.field.transport

/**
 * Why getting into (or opening) a cloud relay session failed, typed so the
 * entry screen can say something specific (I1/K4 map these onto
 * `SessionEntryFailure`). Every one of these happens before audio starts.
 */
sealed interface RelaySessionEntryFailure {
    val description: String

    /** The typed code is not `LOOKUP-SECRET` shaped; rejected offline. */
    data class JoinCodeMalformed(val detail: String) : RelaySessionEntryFailure {
        override val description get() = "join code is not valid: $detail"
    }

    /** The relay has no such lookup code (typo, or revoked by the host). */
    data object JoinCodeUnknown : RelaySessionEntryFailure {
        override val description get() = "no session uses that join code"
    }

    data object JoinCodeExpired : RelaySessionEntryFailure {
        override val description get() = "that join code has expired; ask the host for a new one"
    }

    /** Too many phones resolved this lookup code; the host must issue a new code. */
    data object JoinCodeResolveBudgetSpent : RelaySessionEntryFailure {
        override val description get() = "that join code has been used too often; ask the host for a new one"
    }

    /**
     * The host's phone refused the secret half (SPAKE2 confirmation failed),
     * or the code was already retired after too many wrong attempts.
     */
    data object JoinCodeRejectedByHost : RelaySessionEntryFailure {
        override val description get() = "the host did not accept that join code"
    }

    /** Connected, but the host never answered the code exchange in time. */
    data class JoinCodeExchangeTimedOut(val waitedMilliseconds: Long) : RelaySessionEntryFailure {
        override val description get() = "the host did not answer within ${waitedMilliseconds / MILLISECONDS_PER_SECOND} s"
    }

    /** No HTTP response at all (DNS, refused, timeout, no route). */
    data class RelayUnreachable(val detail: String) : RelaySessionEntryFailure {
        override val description get() = "relay unreachable: $detail"
    }

    /** The relay answered with an error we have no specific meaning for. */
    data class RelayRefused(val httpStatusCode: Int, val detail: String) : RelaySessionEntryFailure {
        override val description get() = "relay refused (HTTP $httpStatusCode): $detail"
    }

    private companion object {
        const val MILLISECONDS_PER_SECOND = 1_000L
    }
}

/** Carries a [RelaySessionEntryFailure] out of suspend entry calls. */
class RelaySessionEntryException(val failure: RelaySessionEntryFailure, cause: Throwable? = null) :
    Exception(failure.description, cause)
