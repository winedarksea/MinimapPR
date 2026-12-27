@file:OptIn(ExperimentalTestApi::class, InternalComposeUiApi::class)

package com.minimappr.field.ui

import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.InternalComposeUiApi
import androidx.compose.ui.LocalSystemTheme
import androidx.compose.ui.SystemTheme
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.toAwtImage
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.SkikoComposeUiTest
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.runSkikoComposeUiTest
import androidx.compose.ui.unit.Density
import com.minimappr.field.classify.FieldRegionalMark
import com.minimappr.field.heard.HeardCall
import com.minimappr.field.heard.HeardSession
import com.minimappr.field.heard.HeardSessionKeeper
import com.minimappr.field.models.FieldModelCatalog
import com.minimappr.field.models.FieldModelFileState
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.permissions.FakeFieldPermissionPlatform
import com.minimappr.field.permissions.FieldPermissionFlow
import com.minimappr.field.permissions.permissionsRequiredToEnter
import com.minimappr.field.session.entry.DiscoveredSession
import com.minimappr.field.session.entry.HostingBlocker
import com.minimappr.field.session.entry.HostingReadiness
import com.minimappr.field.session.entry.HostingReadinessByChoice
import com.minimappr.field.session.entry.JoinTarget
import com.minimappr.field.session.entry.SessionCompatibility
import com.minimappr.field.session.entry.SessionEntryFailure
import com.minimappr.field.session.entry.SessionEntryPreparationStep
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.session.entry.SessionTransportKind
import com.minimappr.field.ui.live.LiveScreenTestTags
import com.minimappr.field.ui.live.LiveScreenUiFixtures
import com.minimappr.field.ui.live.wordsBrokenInside
import com.minimappr.field.ui.settings.FakeFieldModelStore
import com.minimappr.field.ui.settings.FieldSettingsTestTags
import com.minimappr.field.ui.start.FakeSessionEntryCoordinator
import com.minimappr.field.ui.start.StartFlowTestTags
import com.minimappr.field.ui.start.StartFlowUiHarness
import com.minimappr.field.ui.start.StartModelFixtures.memberState
import com.minimappr.field.ui.start.StartModelFixtures.ready
import com.minimappr.field.ui.start.startFlowTestServices
import java.io.File
import javax.imageio.ImageIO
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

private const val PHONE_WIDTH_DP = 360
private const val PHONE_HEIGHT_DP = 740
private const val WHOLE_SETTINGS_HEIGHT_DP = 5_200
private const val PIXELS_PER_DP = 2f
private const val JOIN_CODE_VALIDITY_MS = 600_000L

/**
 * Every main screen in both themes and three text sizes, as
 * `shared/build/ui-gallery/screen-theme-font.png`, for people to look at and
 * compare between builds; nothing compares the pictures. The one thing it
 * checks itself is that no word is broken inside.
 */
class ScreenGalleryScreenshotTest {
    private val outputDirectory = File("build/ui-gallery").apply { mkdirs() }
    private val everyWayReady = HostingReadinessByChoice(HostingReadiness.Ready, HostingReadiness.Ready)
    private val relayMissing = HostingReadinessByChoice(HostingReadiness.Ready, HostingReadiness.Blocked(listOf(HostingBlocker.RELAY_NOT_CONFIGURED)))
    private val models = FakeFieldModelStore(
        listOf(
            memberState(FieldModelCatalog.birdnet, ready),
            memberState(FieldModelCatalog.yamnet, FieldModelFileState.Missing),
            memberState(FieldModelCatalog.droneHead, FieldModelFileState.Missing),
        ),
    )

    private class Drawn(val harness: StartFlowUiHarness, val coordinator: FakeSessionEntryCoordinator, val permissions: FieldPermissionFlow)

    private fun draw(
        screen: String,
        entryState: SessionEntryState = SessionEntryState.Idle,
        heardSession: HeardSession? = null,
        modelStore: FakeFieldModelStore = models,
        heightDp: Int = PHONE_HEIGHT_DP,
        hostingReadiness: HostingReadinessByChoice = relayMissing,
        fontScales: List<Float> = listOf(1f, 1.3f, 2f),
        show: SkikoComposeUiTest.(Drawn) -> Unit = {},
    ) {
        val brokenWords = mutableSetOf<String>()
        for (theme in listOf(SystemTheme.Light, SystemTheme.Dark)) for (fontScale in fontScales) {
            runSkikoComposeUiTest(Size(PHONE_WIDTH_DP * PIXELS_PER_DP, heightDp * PIXELS_PER_DP), Density(PIXELS_PER_DP, fontScale)) {
                val coordinator = FakeSessionEntryCoordinator(entryState, hostingReadiness)
                val permissions = FieldPermissionFlow(FakeFieldPermissionPlatform(), onEntryPermitted = {})
                val heardSessions = HeardSessionKeeper().apply { heardSession?.let(::onRunEnded) }
                val services = startFlowTestServices(coordinator, relayUrl = null).run {
                    FieldAppServices(sessionEntry, settingsStore, modelStore, settingsValidator, classifierChainEditor, appVersionText, permissions, heardSessions)
                }
                val harness = StartFlowUiHarness(this, services) { app -> CompositionLocalProvider(LocalSystemTheme provides theme) { app() } }
                waitForIdle()
                show(Drawn(harness, coordinator, permissions))
                waitForIdle()
                brokenWords += wordsBrokenInside().map { "$screen $fontScale: $it" }
                val file = File(outputDirectory, "$screen-${theme.name.lowercase()}-$fontScale.png")
                assertTrue(ImageIO.write(captureToImage().toAwtImage(), "png", file), "no PNG writer for $file")
            }
        }
        assertEquals(emptySet(), brokenWords)
    }

    private fun SkikoComposeUiTest.tap(testTag: String) {
        onNodeWithTag(testTag).performClick()
        waitForIdle()
    }

    private fun SkikoComposeUiTest.tapScrolled(testTag: String) {
        onNodeWithTag(testTag).performScrollTo()
        tap(testTag)
    }

    @Test
    fun start() {
        draw("start")
        draw("start-no-model", modelStore = FakeFieldModelStore(listOf(memberState(FieldModelCatalog.birdnet, FieldModelFileState.Missing))))
    }

    @Test
    fun soundChoice() = draw("sound-choice") { tapScrolled(StartFlowTestTags.START_SOUNDS) }

    @Test
    fun host() {
        draw("host") { tapScrolled(StartFlowTestTags.START_HOST) }
        draw("host-every-way-ready", hostingReadiness = everyWayReady) { tapScrolled(StartFlowTestTags.START_HOST) }
    }

    @Test
    fun preparingAndFailed() {
        // One long text of each; the other steps and reasons only change the words.
        draw("preparing", SessionEntryState.Preparing(SessionEntryPreparationStep.EXCHANGING_JOIN_CODE_KEYS, SessionTransportKind.CLOUD_RELAY))
        // Started by a tap first, as nothing fails without a request, and Try again needs one.
        fun failedAfterATap(reason: SessionEntryFailure): SkikoComposeUiTest.(Drawn) -> Unit = {
            tapScrolled(StartFlowTestTags.START_SOLO)
            it.coordinator.state.value = SessionEntryState.Failed(reason, SessionTransportKind.LOCAL_WIFI)
        }
        draw("failed", show = failedAfterATap(SessionEntryFailure.HostUnreachable(null)))
        draw("failed-found", show = failedAfterATap(SessionEntryFailure.NoHostAtAddress("192.168.100.200:47480", addressWasTyped = false)))
        draw("failed-address", show = failedAfterATap(SessionEntryFailure.NoHostAtAddress("192.168.100.200:47480", addressWasTyped = true)))
        draw("failed-code", show = failedAfterATap(SessionEntryFailure.WrongJoinCode(remainingAttempts = 2)))
    }

    @Test
    fun join() = draw("join") {
        it.coordinator.discoveredSessions.value =
            listOf(DiscoveredSession("a1", "Pixel 7a", 3, SessionCompatibility.COMPATIBLE, JoinTarget.Discovered("192.0.2.20", 47_480, "a1")))
        tapScrolled(StartFlowTestTags.START_JOIN)
    }

    @Test
    fun relaySetup() = draw("relay-setup") {
        tapScrolled(StartFlowTestTags.START_HOST)
        tapScrolled(StartFlowTestTags.HOST_RELAY_SETUP)
    }

    @Test
    fun hosting() {
        fun hosting(connectedPhones: Int, thenTap: String? = null): SkikoComposeUiTest.(Drawn) -> Unit = {
            it.harness.serviceStatus = LiveScreenUiFixtures.session(LiveScreenUiFixtures.heardOnly, connectedPeerCount = connectedPhones)
            waitForIdle()
            thenTap?.let { tapScrolled(it) }
        }
        val hostingWithFreshCode = LiveScreenUiFixtures.hostingCellular.run {
            copy(joinCode = joinCode.copy(expiresAtUnixMs = System.currentTimeMillis() + JOIN_CODE_VALIDITY_MS))
        }
        draw("live-invite-wifi", LiveScreenUiFixtures.hostingWifi, show = hosting(connectedPhones = 0))
        draw("live-invite-code", hostingWithFreshCode, show = hosting(connectedPhones = 0, LiveScreenTestTags.INVITE_TOGGLE))
        draw("live-hosting", LiveScreenUiFixtures.hostingCellular, show = hosting(connectedPhones = 2))
        draw("live-stop-question", LiveScreenUiFixtures.hostingWifi, show = {
            hosting(connectedPhones = 2)(it)
            tap(LiveScreenTestTags.STOP)
        })
    }

    @Test
    fun live() {
        fun show(status: FieldServiceStatus): SkikoComposeUiTest.(Drawn) -> Unit = {
            it.harness.serviceStatus = status
        }
        draw("live", LiveScreenUiFixtures.hostingWifi, show = show(LiveScreenUiFixtures.session(LiveScreenUiFixtures.pairBearing)))
        draw("live-located", LiveScreenUiFixtures.hostingWifi, show = show(LiveScreenUiFixtures.session(LiveScreenUiFixtures.located, connectedPeerCount = 2)))
        draw("live-solo-nothing-yet", show = show(LiveScreenUiFixtures.solo(LiveScreenUiFixtures.soloPicture.copy(calls = emptyList()))))
    }

    @Test
    fun heard() {
        val calls = (12 downTo 1).map { index ->
            val mark = if (index == 11) FieldRegionalMark.UNUSUAL else FieldRegionalMark.NONE
            HeardCall(if (index % 3 == 0) "House Wren" else "American Robin", index * 600_000L, "heard by this phone", mark)
        }
        draw("heard", heardSession = HeardSession(0, 7_200_000, calls))
        draw("heard-nothing", heardSession = HeardSession(0, 7_200_000, emptyList()))
    }

    @Test
    fun settings() {
        draw("settings") { tap(StartFlowTestTags.START_SETTINGS) }
        draw("settings-whole", heightDp = WHOLE_SETTINGS_HEIGHT_DP, fontScales = listOf(1f)) {
            tap(StartFlowTestTags.START_SETTINGS)
            tap(FieldSettingsTestTags.CHIRP_ADVANCED_TOGGLE)
        }
    }

    @Test
    fun permissions() = draw("permissions") { it.permissions.beginEntry(permissionsRequiredToEnter(null, attended = true), attended = true) }
}
