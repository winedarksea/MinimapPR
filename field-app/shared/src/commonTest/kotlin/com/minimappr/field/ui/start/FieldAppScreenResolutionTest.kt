package com.minimappr.field.ui.start

import com.minimappr.field.node.FieldCaptureServiceState
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.entry.HostJoinCodeDisplay
import com.minimappr.field.session.entry.SessionEntryFailure
import com.minimappr.field.session.entry.SessionEntryPreparationStep
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.session.entry.SessionTransportKind
import kotlin.test.Test
import kotlin.test.assertEquals

class FieldAppScreenResolutionTest {
    private val stopped = FieldServiceStatus()
    private val start = FieldAppRouteStack()
    private val host = start.push(FieldAppRoute.HOST)
    private val settings = start.push(FieldAppRoute.SETTINGS)
    private val wifiHost = SessionEntryState.HostingWifi(listOf("192.168.1.20:47480"), memberCount = 1)
    private val cellularHost = SessionEntryState.HostingCellular(HostJoinCodeDisplay("K7QX-731904", 1_000L, 0, 5), memberCount = 2, relayConnected = true)

    private fun running(mode: FieldServiceMode) = FieldServiceStatus(serviceState = FieldCaptureServiceState.RUNNING, mode = mode)

    @Test
    fun idleShowsTheNavigatedRoute() {
        assertEquals(FieldAppScreen.Route(FieldAppRoute.START), resolveFieldAppScreen(start, SessionEntryState.Idle, stopped))
        assertEquals(FieldAppScreen.Route(FieldAppRoute.HOST), resolveFieldAppScreen(host, SessionEntryState.Idle, stopped))
    }

    @Test
    fun entryStateWinsOverStartFlowRoutes() {
        val preparing = SessionEntryState.Preparing(SessionEntryPreparationStep.ISSUING_JOIN_CODE, SessionTransportKind.CLOUD_RELAY)
        assertEquals(
            FieldAppScreen.Preparing(SessionEntryPreparationStep.ISSUING_JOIN_CODE, SessionTransportKind.CLOUD_RELAY),
            resolveFieldAppScreen(host, preparing, stopped),
        )
        assertEquals(FieldAppScreen.Failed(SessionEntryFailure.NoHostFound), resolveFieldAppScreen(host, SessionEntryState.Failed(SessionEntryFailure.NoHostFound), stopped))
        for (live in listOf(wifiHost, cellularHost, SessionEntryState.Joined(SessionTransportKind.LOCAL_WIFI, "Pixel 7a"))) {
            assertEquals(FieldAppScreen.Live, resolveFieldAppScreen(host, live, stopped))
        }
    }

    @Test
    fun aRunningServiceShowsLiveEvenWithoutTheCoordinator() {
        // Solo and script (`am start`) launches leave the entry state Idle.
        assertEquals(FieldAppScreen.Live, resolveFieldAppScreen(start, SessionEntryState.Idle, running(FieldServiceMode.CAPTURE)))
        assertEquals(FieldAppScreen.Live, resolveFieldAppScreen(start, SessionEntryState.Idle, running(FieldServiceMode.SESSION)))
        assertEquals(FieldAppScreen.ChirpLabRun, resolveFieldAppScreen(start, SessionEntryState.Idle, running(FieldServiceMode.CHIRP_LAB)))
    }

    @Test
    fun settingsAndDeveloperToolsStayOnTopOfARun() {
        assertEquals(FieldAppScreen.Route(FieldAppRoute.SETTINGS), resolveFieldAppScreen(settings, wifiHost, running(FieldServiceMode.SESSION)))
        val developer = settings.push(FieldAppRoute.DEVELOPER_CHIRP_LAB)
        assertEquals(FieldAppScreen.Route(FieldAppRoute.DEVELOPER_CHIRP_LAB), resolveFieldAppScreen(developer, SessionEntryState.Idle, running(FieldServiceMode.CHIRP_LAB)))
    }

    @Test
    fun backPopsRoutesCancelsEntryAndLeavesLiveToThePlatform() {
        assertEquals(FieldAppBackAction.NotHandled, fieldAppBackAction(FieldAppScreen.Route(FieldAppRoute.START), start))
        assertEquals(FieldAppBackAction.PopRoute(start), fieldAppBackAction(FieldAppScreen.Route(FieldAppRoute.HOST), host))
        val preparing = FieldAppScreen.Preparing(SessionEntryPreparationStep.CONNECTING_TO_HOST, null)
        assertEquals(FieldAppBackAction.CancelSessionEntry, fieldAppBackAction(preparing, host))
        assertEquals(FieldAppBackAction.CancelSessionEntry, fieldAppBackAction(FieldAppScreen.Failed(SessionEntryFailure.NoHostFound), host))
        assertEquals(FieldAppBackAction.NotHandled, fieldAppBackAction(FieldAppScreen.Live, start))
        assertEquals(FieldAppBackAction.NotHandled, fieldAppBackAction(FieldAppScreen.ChirpLabRun, start))
    }

    @Test
    fun backFromSettingsOverLiveReturnsToLive() {
        val back = fieldAppBackAction(resolveFieldAppScreen(settings, wifiHost, stopped), settings) as FieldAppBackAction.PopRoute
        assertEquals(FieldAppScreen.Live, resolveFieldAppScreen(back.remaining, wifiHost, stopped))
    }

    @Test
    fun failedBackThroughCancelReturnsToTheChoiceThatFailed() {
        val coordinator = FakeSessionEntryCoordinator(SessionEntryState.Failed(SessionEntryFailure.NoWifiNetwork))
        assertEquals(FieldAppBackAction.CancelSessionEntry, fieldAppBackAction(resolveFieldAppScreen(host, coordinator.state.value, stopped), host))
        coordinator.cancel()
        assertEquals(FieldAppScreen.Route(FieldAppRoute.HOST), resolveFieldAppScreen(host, coordinator.state.value, stopped))
    }
}
