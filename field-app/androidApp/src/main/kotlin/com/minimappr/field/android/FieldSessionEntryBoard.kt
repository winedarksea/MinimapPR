package com.minimappr.field.android

import com.minimappr.field.session.entry.SessionEntryState
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Process-wide session entry state, shared by the foreground service (which
 * runs the session and prints `SESSION_ENTRY` in dumpsys) and the activity's
 * [AndroidSessionEntryCoordinator] (the Start flow). It outlives a run, so a
 * failure stays readable after the service has stopped itself.
 */
object FieldSessionEntryBoard {
    private val mutableState = MutableStateFlow<SessionEntryState>(SessionEntryState.Idle)
    val state: StateFlow<SessionEntryState> = mutableState.asStateFlow()

    /** "New code" for the running relay host; null when no relay host is running. */
    @Volatile
    var joinCodeReissuer: (suspend () -> Unit)? = null

    fun publish(state: SessionEntryState) {
        mutableState.value = state
    }
}
