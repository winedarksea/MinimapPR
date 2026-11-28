package com.minimappr.field.session.entry

/** What the Start flow asks the service to do. */
sealed interface SessionEntryRequest {
    data class Host(val choice: HostingChoice) : SessionEntryRequest
    data class Join(val target: JoinTarget) : SessionEntryRequest
    data object Solo : SessionEntryRequest
}
