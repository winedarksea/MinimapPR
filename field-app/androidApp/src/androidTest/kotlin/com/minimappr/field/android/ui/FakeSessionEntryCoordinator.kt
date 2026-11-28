package com.minimappr.field.android.ui

import com.minimappr.field.session.entry.DiscoveredSession
import com.minimappr.field.session.entry.HostingReadiness
import com.minimappr.field.session.entry.HostingReadinessByChoice
import com.minimappr.field.session.entry.SessionEntryCoordinator
import com.minimappr.field.session.entry.SessionEntryRequest
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.ui.settings.FieldSettingsSessionAuthority
import kotlinx.coroutines.flow.MutableStateFlow

/**
 * Scriptable [SessionEntryCoordinator] (copy of the commonTest fake, which
 * androidTest cannot see). [onStart] lets a test move the state the way the
 * real service would (e.g. Host over Wi-Fi → HostingWifi).
 */
class FakeSessionEntryCoordinator(
    initialState: SessionEntryState = SessionEntryState.Idle,
    initialReadiness: HostingReadinessByChoice = HostingReadinessByChoice(HostingReadiness.Ready, HostingReadiness.Ready),
    private val onStart: (FakeSessionEntryCoordinator, SessionEntryRequest) -> Unit = { _, _ -> },
) : SessionEntryCoordinator {
    override val state = MutableStateFlow(initialState)
    override val discoveredSessions = MutableStateFlow<List<DiscoveredSession>>(emptyList())
    override val hostingReadiness = MutableStateFlow(initialReadiness)
    override val settingsAuthority = MutableStateFlow<FieldSettingsSessionAuthority>(FieldSettingsSessionAuthority.ThisPhone)

    val startedRequests = mutableListOf<SessionEntryRequest>()
    var cancelCount = 0
        private set

    override fun start(request: SessionEntryRequest) {
        startedRequests += request
        onStart(this, request)
    }

    override fun cancel() {
        cancelCount++
        state.value = SessionEntryState.Idle
    }

    override fun reissueJoinCode() = Unit
}
