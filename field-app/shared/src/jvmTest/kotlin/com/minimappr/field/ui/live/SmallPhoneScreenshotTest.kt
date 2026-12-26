@file:OptIn(ExperimentalTestApi::class)

package com.minimappr.field.ui.live

import androidx.compose.ui.graphics.toAwtImage
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.SkikoComposeUiTest
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import com.minimappr.field.classify.FieldRegionalMark
import com.minimappr.field.heard.HeardCall
import com.minimappr.field.heard.HeardSession
import com.minimappr.field.heard.HeardSessionKeeper
import com.minimappr.field.models.FieldModelCatalog
import com.minimappr.field.models.FieldModelFileState
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.ui.FieldAppServices
import com.minimappr.field.ui.settings.FakeFieldModelStore
import com.minimappr.field.ui.start.FakeSessionEntryCoordinator
import com.minimappr.field.ui.start.StartFlowTestTags
import com.minimappr.field.ui.start.StartFlowUiHarness
import com.minimappr.field.ui.start.StartModelFixtures
import com.minimappr.field.ui.start.startFlowTestServices
import java.io.File
import javax.imageio.ImageIO
import kotlin.test.Test
import kotlin.test.assertTrue

/** Draws Start and Live at 360 × 740 dp into `shared/build/ui-screenshots`, for people to look at; nothing compares the pictures. */
class SmallPhoneScreenshotTest {
    private val outputDirectory = File("build/ui-screenshots").apply { mkdirs() }

    private fun draw(
        name: String,
        status: FieldServiceStatus = FieldServiceStatus(),
        entryState: SessionEntryState = SessionEntryState.Idle,
        birdModel: FieldModelFileState = StartModelFixtures.ready,
        heardSessions: HeardSessionKeeper = HeardSessionKeeper(),
        prepare: SkikoComposeUiTest.() -> Unit = {},
    ) = listOf(1f, 1.5f).forEach { fontScale ->
        runSmallPhoneUiTest(fontScale) {
            val models = FakeFieldModelStore(listOf(StartModelFixtures.memberState(FieldModelCatalog.birdnet, birdModel)))
            val services = startFlowTestServices(FakeSessionEntryCoordinator(entryState), relayUrl = null).run {
                FieldAppServices(sessionEntry, settingsStore, models, settingsValidator, classifierChainEditor, appVersionText, heardSessions = heardSessions)
            }
            StartFlowUiHarness(this, services).serviceStatus = status
            waitForIdle()
            prepare()
            waitForIdle()
            val file = File(outputDirectory, "$name-text-$fontScale.png")
            assertTrue(ImageIO.write(captureToImage().toAwtImage(), "png", file), "no PNG writer for $file")
        }
    }

    @Test
    fun start() {
        draw("start-ready")
        draw("start-no-model", birdModel = FieldModelFileState.Missing)
        draw("start-downloading", birdModel = FieldModelFileState.Downloading(20_000_000, 80_000_000))
        draw("start-download-failed", birdModel = FieldModelFileState.Failed("no space left"))
        draw("start-download-failed-details", birdModel = FieldModelFileState.Failed("connection closed after 1048576 of 80300000 bytes")) {
            onNodeWithTag(StartFlowTestTags.START_BANNER_DETAILS_TOGGLE).performClick()
        }
    }

    @Test
    fun heardThisSession() {
        val calls = (12 downTo 1).map { HeardCall(if (it % 3 == 0) "House Wren" else "American Robin", it * 600_000L, "heard near this phone", when (it) { 11 -> FieldRegionalMark.UNUSUAL; 9 -> FieldRegionalMark.UNCERTAIN; else -> FieldRegionalMark.NONE }) }
        for ((name, session) in mapOf("heard-calls" to HeardSession(0, 7_200_000, calls, leftOutCallCount = 40), "heard-nothing" to HeardSession(0, 7_200_000, emptyList()))) {
            draw(name, heardSessions = HeardSessionKeeper().apply { onRunEnded(session) })
        }
    }

    @Test
    fun live() {
        draw("live-solo", LiveScreenUiFixtures.solo(LiveScreenUiFixtures.soloPicture))
        draw("live-pair-bearing", LiveScreenUiFixtures.session(LiveScreenUiFixtures.pairBearing), LiveScreenUiFixtures.hostingWifi)
        draw("live-located", LiveScreenUiFixtures.session(LiveScreenUiFixtures.located, connectedPeerCount = 2), LiveScreenUiFixtures.hostingCellular)
        draw("live-placed-earlier", LiveScreenUiFixtures.session(LiveScreenUiFixtures.placedEarlier, connectedPeerCount = 2))
        draw("live-crowded", LiveScreenUiFixtures.session(LiveScreenUiFixtures.crowded, connectedPeerCount = 2))
        draw("live-uncertain", LiveScreenUiFixtures.uncertainWrenAfterARobin)
        draw("live-uncertain-only", LiveScreenUiFixtures.uncertainWrenOnly) {
            onNodeWithTag(LiveScreenTestTags.speciesCard(LiveSoundKey.Species(LiveTestPictures.wrenId))).performScrollTo().performClick()
        }
        draw("live-stop-question", LiveScreenUiFixtures.session(LiveScreenUiFixtures.heardOnly, connectedPeerCount = 2)) {
            onNodeWithTag(LiveScreenTestTags.STOP).performClick()
        }
        draw("live-invite-open", LiveScreenUiFixtures.session(LiveScreenUiFixtures.heardOnly, connectedPeerCount = 0), LiveScreenUiFixtures.hostingCellular) {
            onNodeWithTag(LiveScreenTestTags.INVITE_TOGGLE).performClick()
        }
        draw("live-row-detail", LiveScreenUiFixtures.session(LiveScreenUiFixtures.located, connectedPeerCount = 2)) {
            onNodeWithTag(LiveScreenTestTags.speciesCard(LiveSoundKey.Species(LiveTestPictures.robinId))).performScrollTo().performClick()
            onNodeWithTag(LiveScreenTestTags.DETAILS_TOGGLE).performScrollTo().performClick()
        }
    }
}
