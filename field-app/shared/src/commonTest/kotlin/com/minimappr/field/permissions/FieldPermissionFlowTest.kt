package com.minimappr.field.permissions

import com.minimappr.field.permissions.FieldPermissionStanding.GRANTED
import com.minimappr.field.permissions.FieldPermissionStanding.NOT_ASKED
import com.minimappr.field.permissions.FieldPermissionStanding.REFUSED_CAN_ASK_AGAIN
import com.minimappr.field.permissions.FieldPermissionStanding.REFUSED_FOR_GOOD
import com.minimappr.field.permissions.FieldPermissionStanding.REFUSED_MAYBE_FOR_GOOD
import com.minimappr.field.permissions.FieldRuntimePermission.LOCAL_NETWORK
import com.minimappr.field.permissions.FieldRuntimePermission.LOCATION
import com.minimappr.field.permissions.FieldRuntimePermission.MICROPHONE
import com.minimappr.field.permissions.FieldRuntimePermission.MOTION
import com.minimappr.field.permissions.FieldRuntimePermission.NOTIFICATIONS
import com.minimappr.field.session.entry.SessionTransportKind
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class FieldPermissionFlowTest {
    private var platform = FakeFieldPermissionPlatform()
    private var starts = 0
    private val unattendedRefusals = mutableListOf<FieldRuntimePermission>()
    private var refreshes = 0

    private fun flow(runIsAttended: Boolean = true) = FieldPermissionFlow(
        platform, runIsAttended, onEntryPermitted = { starts++ },
        onUnattendedEntryRefused = { unattendedRefusals += it }, onStandingsRefreshed = { refreshes++ },
    )

    private val solo = permissionsRequiredToEnter(transport = null, attended = true)
    private val soloListening = FieldPermissionFeatureUse(listening = true, withOtherPhones = false, flagsUnusualBirds = false)

    private fun FieldPermissionFlow.standing(permission: FieldRuntimePermission) = state.value.standingOf(permission)

    @Test
    fun freshListenExplainsTheMicrophoneThenAsksOnlyForIt() {
        val flow = flow()
        flow.beginEntry(solo, attended = true)
        assertEquals(MICROPHONE, flow.state.value.entryPrompt)
        assertTrue(platform.dialogs.isEmpty(), "the explanation comes before the dialog")
        assertEquals(0, starts)

        flow.confirmEntryPrompt()
        assertEquals(listOf(MICROPHONE), platform.dialogs)
        platform.allow(flow, MICROPHONE)
        flow.onReturnToApp()

        assertEquals(1, starts, "the answer starts the run once, the resume after it does not")
        assertNull(flow.state.value.entryPrompt)
        assertEquals(listOf(MICROPHONE), platform.dialogs)
    }

    @Test
    fun aRefusedMicrophoneOffersAnotherTryAndTheSecondRefusalOnlySettings() {
        val flow = flow()
        flow.beginEntry(solo, attended = true)
        flow.confirmEntryPrompt()
        platform.refuse(flow, MICROPHONE)
        assertEquals(MICROPHONE, flow.state.value.entryPrompt)
        assertEquals(REFUSED_CAN_ASK_AGAIN, flow.standing(MICROPHONE))

        flow.confirmEntryPrompt()
        platform.refuse(flow, MICROPHONE)
        assertEquals(REFUSED_FOR_GOOD, flow.standing(MICROPHONE))
        assertEquals(0, starts)

        flow.openSystemSettings(MICROPHONE)
        platform.granted += MICROPHONE
        flow.onReturnToApp()
        assertEquals(1, starts, "granted in Android's settings: the waiting start goes on")
    }

    @Test
    fun refusedForGoodIsStillKnownAfterAnAppRestart() {
        val firstProcess = flow()
        repeat(2) { platform.refuse(firstProcess, MICROPHONE) }
        assertEquals(REFUSED_FOR_GOOD, flow().standing(MICROPHONE))
    }

    @Test
    fun swipingTheDialogAwayIsNotTakenForAPermanentRefusal() {
        val flow = flow()
        platform.swipeAway(flow, MICROPHONE)
        assertEquals(REFUSED_MAYBE_FOR_GOOD, flow.standing(MICROPHONE))
        assertTrue(flow.standing(MICROPHONE).askingAgainCanHelp && flow.standing(MICROPHONE).systemSettingsCanHelp)
    }

    @Test
    fun askEveryTimeInSystemSettingsMakesAskingPossibleAgain() {
        val flow = flow()
        flow.beginEntry(solo, attended = true)
        repeat(2) { platform.refuse(flow, MICROPHONE) }
        flow.openSystemSettings(MICROPHONE)
        flow.onReturnToApp()
        assertEquals(REFUSED_MAYBE_FOR_GOOD, flow.standing(MICROPHONE))
        assertEquals(MICROPHONE, flow.state.value.entryPrompt)
    }

    @Test
    fun aGrantForOnlyThisTimeThatExpiredIsAskedAfresh() {
        val flow = flow()
        platform.refuse(flow, MICROPHONE)
        platform.allow(flow, MICROPHONE)
        platform.granted -= MICROPHONE
        flow.onReturnToApp()
        assertEquals(NOT_ASKED, flow.standing(MICROPHONE))
    }

    @Test
    fun aDroppedRequestIsNoRefusal() {
        val flow = flow()
        flow.beginEntry(solo, attended = true)
        flow.onSystemAnswer(emptyMap())
        assertEquals(NOT_ASKED, flow.standing(MICROPHONE))
        assertEquals(MICROPHONE, flow.state.value.entryPrompt)
    }

    @Test
    fun rotationKeepsTheWaitingStartWithoutASecondDialog() {
        flow().apply { beginEntry(solo, attended = true); confirmEntryPrompt() }
        val recreated = flow()
        recreated.restoreEntry(solo)
        recreated.onReturnToApp()
        assertEquals(MICROPHONE, recreated.state.value.entryPrompt)
        assertEquals(1, platform.dialogs.size)
        platform.allow(recreated, MICROPHONE)
        assertEquals(1, starts)
    }

    @Test
    fun aRestoredStartWhosePermissionWasGrantedMeanwhileWaitsForTheVisibleActivity() {
        platform.granted += MICROPHONE
        val recreated = flow()
        recreated.restoreEntry(solo)
        assertEquals(0, starts)
        recreated.onReturnToApp()
        assertEquals(1, starts)
    }

    @Test
    fun aCancelledStartNeverRunsLater() {
        val flow = flow()
        flow.beginEntry(solo, attended = true)
        flow.cancelEntry()
        platform.granted += MICROPHONE
        flow.onReturnToApp()
        assertEquals(0, starts)
        assertFalse(flow.entryIsWaiting)
    }

    @Test
    fun aScriptLaunchWithTheMicrophoneStartsAtOnceAndOffersNothing() {
        platform = FakeFieldPermissionPlatform(deviceSdk = 37, targetSdk = 37)
        platform.granted += MICROPHONE
        for (transport in listOf(null, SessionTransportKind.LOCAL_WIFI, SessionTransportKind.CLOUD_RELAY)) {
            starts = 0
            val flow = flow()
            flow.beginEntry(permissionsRequiredToEnter(transport, attended = false), attended = false)
            assertEquals(1, starts, "$transport")
            assertNull(flow.state.value.optionalPermissionToOffer(FieldPermissionFeatureUse(true, true, true)))
        }
        assertTrue(platform.dialogs.isEmpty())
    }

    @Test
    fun aScriptLaunchWithoutTheMicrophoneAsksOnlyForItAndReportsARefusal() {
        val flow = flow()
        flow.beginEntry(permissionsRequiredToEnter(SessionTransportKind.LOCAL_WIFI, attended = false), attended = false)
        assertEquals(listOf(MICROPHONE), platform.dialogs)
        assertNull(flow.state.value.entryPrompt)
        platform.refuse(flow, MICROPHONE)
        assertEquals(listOf(MICROPHONE), unattendedRefusals)
        assertEquals(MICROPHONE, flow.state.value.entryPrompt, "someone at the phone can still recover")
    }

    @Test
    fun wifiSessionsOnAndroid17ExplainEachPermissionInTurn() {
        platform = FakeFieldPermissionPlatform(deviceSdk = 37, targetSdk = 37)
        val flow = flow()
        flow.beginEntry(permissionsRequiredToEnter(SessionTransportKind.LOCAL_WIFI, attended = true), attended = true)
        flow.confirmEntryPrompt()
        platform.allow(flow, MICROPHONE)
        assertEquals(LOCAL_NETWORK, flow.state.value.entryPrompt)
        assertEquals(listOf(MICROPHONE), platform.dialogs)
        flow.confirmEntryPrompt()
        platform.allow(flow, LOCAL_NETWORK)
        assertEquals(1, starts)
    }

    @Test
    fun soloAndCellularNeedOnlyTheMicrophone() {
        assertEquals(listOf(MICROPHONE), permissionsRequiredToEnter(null, attended = true))
        assertEquals(listOf(MICROPHONE), permissionsRequiredToEnter(SessionTransportKind.CLOUD_RELAY, attended = true))
    }

    @Test
    fun permissionsExistOnlyWhereAndroidHasThem() {
        assertFalse(runtimePermissionExists(NOTIFICATIONS, deviceSdk = 32, targetSdk = 36))
        assertTrue(runtimePermissionExists(NOTIFICATIONS, deviceSdk = 33, targetSdk = 36))
        assertFalse(runtimePermissionExists(LOCAL_NETWORK, deviceSdk = 36, targetSdk = 37))
        assertFalse(runtimePermissionExists(LOCAL_NETWORK, deviceSdk = 37, targetSdk = 36), "INTERNET implies it below target 37")
        assertTrue(runtimePermissionExists(LOCAL_NETWORK, deviceSdk = 37, targetSdk = 37))
    }

    @Test
    fun notificationsAreOfferedOnlyOnceListeningAndARefusalChangesNothingElse() {
        platform.granted += MICROPHONE
        val flow = flow()
        assertNull(flow.state.value.optionalPermissionToOffer(soloListening.copy(listening = false)))
        assertEquals(NOTIFICATIONS, flow.state.value.optionalPermissionToOffer(soloListening))
        flow.askForOptional(NOTIFICATIONS)
        platform.refuse(flow, NOTIFICATIONS)
        assertNull(flow.state.value.optionalPermissionToOffer(soloListening), "asked once")
        assertNull(flow.state.value.entryPrompt)
        assertEquals(GRANTED, flow.standing(MICROPHONE))
    }

    @Test
    fun beforeAndroid13NotificationsAreNeverOffered() {
        platform = FakeFieldPermissionPlatform(deviceSdk = 32)
        assertNull(flow().state.value.optionalPermissionToOffer(soloListening))
    }

    @Test
    fun locationAndMotionAreOfferedOnlyWithTheirFeature() {
        platform.granted += NOTIFICATIONS
        val flow = flow()
        assertNull(flow.state.value.optionalPermissionToOffer(soloListening))
        assertEquals(LOCATION, flow.state.value.optionalPermissionToOffer(soloListening.copy(flagsUnusualBirds = true)))
        assertEquals(LOCATION, flow.state.value.optionalPermissionToOffer(soloListening.copy(withOtherPhones = true)))
        flow.declineOffer(LOCATION)
        assertNull(flow.state.value.optionalPermissionToOffer(soloListening.copy(flagsUnusualBirds = true)))
        assertEquals(MOTION, flow.state.value.optionalPermissionToOffer(soloListening.copy(withOtherPhones = true)))
        assertNull(flow().state.value.optionalPermissionToOffer(soloListening.copy(flagsUnusualBirds = true)), "remembered")
    }

    @Test
    fun switchingAFeatureOnAsksOnceButSettingsAlwaysOffersAWay() {
        val flow = flow()
        flow.declineOffer(LOCATION)
        flow.askBecauseFeatureWasSwitchedOn(LOCATION)
        assertEquals(listOf(LOCATION), platform.dialogs)
        platform.refuse(flow, LOCATION)
        flow.askBecauseFeatureWasSwitchedOn(LOCATION)
        assertEquals(1, platform.dialogs.size)
        flow.askForOptional(LOCATION)
        platform.refuse(flow, LOCATION)
        flow.askForOptional(LOCATION)
        assertEquals(2, platform.dialogs.size)
        assertEquals(listOf(LOCATION), platform.settingsOpened)
    }

    @Test
    fun theServiceIsToldAfterAnswersAndReturns() {
        val flow = flow()
        platform.allow(flow, LOCATION)
        flow.onReturnToApp()
        assertEquals(2, refreshes)
    }
}
