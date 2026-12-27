package com.minimappr.field.session

import com.minimappr.field.session.entry.SessionEntryFailure
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.withTimeoutOrNull

/**
 * Returns once the host has answered for the first time; throws a
 * [SessionEntryFailedException] with [noAnswer] when it has not within
 * [timeoutMilliseconds]. The transport itself retries for ever, which is
 * right for a link that was lost and wrong for an address nobody is at.
 */
suspend fun requireFirstAnswerFromLanHost(status: Flow<FieldSessionStatus>, noAnswer: SessionEntryFailure.NoHostAtAddress, timeoutMilliseconds: Long) {
    withTimeoutOrNull(timeoutMilliseconds) { status.first { it.transport.connectedPeerCount > 0 || it.sync?.joined == true } }
        ?: throw SessionEntryFailedException(noAnswer)
}
