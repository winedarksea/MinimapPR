package com.minimappr.field.ui.start

import com.minimappr.field.session.entry.DiscoveredSession
import com.minimappr.field.session.entry.HostingReadiness
import com.minimappr.field.session.entry.HostingReadinessByChoice
import com.minimappr.field.session.entry.SessionEntryCoordinator
import com.minimappr.field.session.entry.SessionEntryRequest
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.ui.settings.FieldSettingsSessionAuthority
import kotlinx.coroutines.flow.MutableStateFlow

/**
 * Scriptable [SessionEntryCoordinator] for start-flow tests: tests set the
 * flows, and every action is recorded. Wave 4's Compose UI tests can copy
 * it into androidTest (commonTest is not visible there).
 */
class FakeSessionEntryCoordinator(
    initialState: SessionEntryState = SessionEntryState.Idle,
    initialReadiness: HostingReadinessByChoice = HostingReadinessByChoice(HostingReadiness.Ready, HostingReadiness.Ready),
) : SessionEntryCoordinator {
    override val state = MutableStateFlow(initialState)
    override val discoveredSessions = MutableStateFlow<List<DiscoveredSession>>(emptyList())
    override val hostingReadiness = MutableStateFlow(initialReadiness)
    override val settingsAuthority = MutableStateFlow<FieldSettingsSessionAuthority>(FieldSettingsSessionAuthority.ThisPhone)

    val startedRequests = mutableListOf<SessionEntryRequest>()
    var cancelCount = 0
        private set
    var reissueCount = 0
        private set

    override fun start(request: SessionEntryRequest) {
        startedRequests += request
    }

    override fun cancel() {
        cancelCount++
        state.value = SessionEntryState.Idle
    }

    override fun reissueJoinCode() {
        reissueCount++
    }
}
