package com.minimappr.field.android.ui

import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertTextContains
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.test.ext.junit.runners.AndroidJUnit4
import com.minimappr.field.ffi.parseFieldPhoneClassifierChain
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.models.FieldModelMemberIds
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.entry.DiscoveredSession
import com.minimappr.field.session.entry.HostingChoice
import com.minimappr.field.session.entry.JoinTarget
import com.minimappr.field.session.entry.SessionCompatibility
import com.minimappr.field.session.entry.SessionEntryRequest
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.ui.FieldApp
import com.minimappr.field.ui.FieldAppActions
import com.minimappr.field.ui.FieldAppServices
import com.minimappr.field.ui.live.LiveScreenTestTags
import com.minimappr.field.ui.settings.FieldSettingsTestTags
import com.minimappr.field.ui.start.StartFlowTestTags
import kotlinx.coroutines.flow.MutableStateFlow
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

/**
 * The Start flow driven through its test tags with a fake session-entry
 * coordinator (no service, no audio, no network): Start → Host → Live,
 * Start → Join row, Settings' drone-detection switch, Settings from Live.
 */
@RunWith(AndroidJUnit4::class)
class StartFlowUiTest {
    @get:Rule
    val composeRule = createComposeRule()

    private val settleTimeoutMilliseconds = 5_000L
    private val hostWifiAddress = "192.168.1.20:47480"

    private fun showApp(services: FieldAppServices, serviceStatus: MutableStateFlow<FieldServiceStatus> = MutableStateFlow(FieldServiceStatus())) {
        composeRule.setContent {
            val status by serviceStatus.collectAsState()
            FieldApp(status, ffiSurfaceVersion = 0, discoveredHosts = emptyList(), actions = FieldAppActions(), services = services)
        }
    }

    private fun hostingOverWifiCoordinator() = FakeSessionEntryCoordinator(
        onStart = { coordinator, request ->
            if (request == SessionEntryRequest.Host(HostingChoice.Wifi)) {
                coordinator.state.value = SessionEntryState.HostingWifi(listOf(hostWifiAddress), memberCount = 1)
            }
        },
    )

    @Test
    fun startHostOverWifiOpensLiveWithTheInviteCard() {
        val coordinator = hostingOverWifiCoordinator()
        showApp(fieldAppUiTestServices(coordinator).first)

        composeRule.onNodeWithTag(StartFlowTestTags.START_SCREEN).assertIsDisplayed()
        composeRule.onNodeWithTag(StartFlowTestTags.START_HOST).performScrollTo().performClick()
        composeRule.onNodeWithTag(StartFlowTestTags.HOST_SCREEN).assertIsDisplayed()
        composeRule.onNodeWithTag(StartFlowTestTags.HOST_WIFI).performScrollTo().performClick()

        assertEquals(listOf<SessionEntryRequest>(SessionEntryRequest.Host(HostingChoice.Wifi)), coordinator.startedRequests)
        composeRule.onNodeWithTag(StartFlowTestTags.LIVE_CONTAINER).assertIsDisplayed()
        composeRule.onNodeWithTag(LiveScreenTestTags.INVITE_WIFI_TEXT).performScrollTo().assertTextContains(UI_TEST_PHONE_NAME, substring = true)
        composeRule.onNodeWithTag(LiveScreenTestTags.INVITE_WIFI_ADDRESSES).assertTextContains(hostWifiAddress, substring = true)
    }

    @Test
    fun liveStopCancelsAndReturnsToStart() {
        val coordinator = hostingOverWifiCoordinator()
        showApp(fieldAppUiTestServices(coordinator).first)
        composeRule.onNodeWithTag(StartFlowTestTags.START_HOST).performScrollTo().performClick()
        composeRule.onNodeWithTag(StartFlowTestTags.HOST_WIFI).performScrollTo().performClick()

        composeRule.onNodeWithTag(LiveScreenTestTags.STOP).performScrollTo().performClick()

        assertEquals(1, coordinator.cancelCount)
        // Join / Host were popped when Live opened, so Stop lands on Start, not Host.
        composeRule.onNodeWithTag(StartFlowTestTags.START_SCREEN).assertIsDisplayed()
    }

    @Test
    fun startJoinRowTapJoinsThatSession() {
        val coordinator = FakeSessionEntryCoordinator()
        val target = JoinTarget.Discovered("192.168.1.31", 47480, "00112233")
        coordinator.discoveredSessions.value = listOf(
            DiscoveredSession("host-a", "Pixel 7a", memberCount = 2, compatibility = SessionCompatibility.COMPATIBLE, joinTarget = target),
        )
        showApp(fieldAppUiTestServices(coordinator).first)

        composeRule.onNodeWithTag(StartFlowTestTags.START_JOIN).performScrollTo().performClick()
        composeRule.onNodeWithTag(StartFlowTestTags.JOIN_SCREEN).assertIsDisplayed()
        composeRule.onNodeWithTag(StartFlowTestTags.joinRow("host-a")).performScrollTo().performClick()

        assertEquals(listOf<SessionEntryRequest>(SessionEntryRequest.Join(target)), coordinator.startedRequests)
    }

    @Test
    fun droneCategorySwitchWritesBothChainMembers() {
        val coordinator = FakeSessionEntryCoordinator()
        val (services, settingsStore) = fieldAppUiTestServices(coordinator)
        showApp(services)
        fun enabledMemberIds() = parseFieldPhoneClassifierChain(settingsStore.settings.value.session.classifierChainJson)
            .members.filter { it.enabled }.map { it.memberId }.toSet()
        // Drone detection is off by default.
        assertEquals(setOf(FieldModelMemberIds.BIRDNET), enabledMemberIds())

        composeRule.onNodeWithTag(StartFlowTestTags.START_SETTINGS).performClick()
        composeRule.onNodeWithTag(FieldSettingsTestTags.SCREEN).assertIsDisplayed()
        composeRule.onNodeWithTag(FieldSettingsTestTags.soundCategorySwitch(FieldReportableSoundCategory.DRONE)).performScrollTo().performClick()

        composeRule.waitUntil(settleTimeoutMilliseconds) { FieldModelMemberIds.DRONE_HEAD in enabledMemberIds() }
        assertEquals(setOf(FieldModelMemberIds.BIRDNET, FieldModelMemberIds.YAMNET, FieldModelMemberIds.DRONE_HEAD), enabledMemberIds())

        composeRule.onNodeWithTag(FieldSettingsTestTags.soundCategorySwitch(FieldReportableSoundCategory.DRONE)).performScrollTo().performClick()
        composeRule.waitUntil(settleTimeoutMilliseconds) { enabledMemberIds() == setOf(FieldModelMemberIds.BIRDNET) }
    }

    @Test
    fun settingsOpensFromLiveAndBackReturnsToLive() {
        val coordinator = hostingOverWifiCoordinator()
        showApp(fieldAppUiTestServices(coordinator).first)
        composeRule.onNodeWithTag(StartFlowTestTags.START_HOST).performScrollTo().performClick()
        composeRule.onNodeWithTag(StartFlowTestTags.HOST_WIFI).performScrollTo().performClick()

        composeRule.onNodeWithTag(LiveScreenTestTags.SETTINGS).performScrollTo().performClick()
        composeRule.onNodeWithTag(FieldSettingsTestTags.SCREEN).assertIsDisplayed()
        composeRule.onNodeWithTag(FieldSettingsTestTags.BACK).performClick()

        composeRule.onNodeWithTag(StartFlowTestTags.LIVE_CONTAINER).assertIsDisplayed()
    }
}
