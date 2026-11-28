package com.minimappr.field.session.entry

/** What the Start flow and the Invite card can ask of the session service. State comes back as [SessionEntryState]. */
interface SessionEntryActions {
    fun start(request: SessionEntryRequest)

    /** Leaves whatever is preparing or running and returns to [SessionEntryState.Idle]. */
    fun cancel()

    /** Cellular host only: replaces the join code (resets its wrong-attempt count). No-op otherwise. */
    fun reissueJoinCode()
}
