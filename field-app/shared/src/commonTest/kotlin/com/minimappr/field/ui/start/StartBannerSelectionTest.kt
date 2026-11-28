package com.minimappr.field.ui.start

import com.minimappr.field.models.FieldChainMemberModelManifest
import com.minimappr.field.models.FieldChainMemberModelState
import com.minimappr.field.models.FieldModelCatalog
import com.minimappr.field.models.FieldModelFileIntegrity
import com.minimappr.field.models.FieldModelFileSource
import com.minimappr.field.models.FieldModelFileState
import com.minimappr.field.models.FieldModelFileStatus
import com.minimappr.field.models.FieldModelMemberIds
import com.minimappr.field.ui.settings.ClassifierChainParseResult
import com.minimappr.field.ui.settings.FakeClassifierChainEditor
import com.minimappr.field.ui.theme.FieldStatusTone
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

class StartBannerSelectionTest {
    private val editor = FakeClassifierChainEditor()
    private val defaultChain = editor.parseMembers(FakeClassifierChainEditor.DEFAULT_CHAIN)
    private val droneOnChain = editor.parseMembers("birdnet||1|0.25;yamnet||1|0.25;drone_head|yamnet|1|0.5")
    private val ready = FieldModelFileState.Ready(FieldModelFileSource.DOWNLOADED, FieldModelFileIntegrity.SHA256_VERIFIED)

    private fun member(manifest: FieldChainMemberModelManifest, state: FieldModelFileState) =
        FieldChainMemberModelState(manifest, manifest.files.map { FieldModelFileStatus(it, state, bytesUsedOnDevice = 0, deletableBytes = 0) })

    private fun models(birdnet: FieldModelFileState, yamnet: FieldModelFileState = ready, droneHead: FieldModelFileState = ready) = listOf(
        member(FieldModelCatalog.birdnet, birdnet),
        member(FieldModelCatalog.yamnet, yamnet),
        member(FieldModelCatalog.droneHead, droneHead),
    )

    @Test
    fun noBannerWhenEveryEnabledModelIsReady() {
        assertNull(selectStartBanner(defaultChain, models(birdnet = ready, yamnet = FieldModelFileState.Missing)))
    }

    @Test
    fun missingBirdModelOffersADownloadWithItsSize() {
        val banner = selectStartBanner(defaultChain, models(birdnet = FieldModelFileState.Missing))!!
        assertEquals("Bird model not downloaded, 80.3 MB", banner.message)
        assertEquals(FieldStatusTone.WARNING, banner.tone)
        assertEquals(StartBannerAction.DownloadModel(FieldModelMemberIds.BIRDNET, "Download"), banner.action)
    }

    @Test
    fun downloadingShowsProgressWithoutAnAction() {
        val banner = selectStartBanner(defaultChain, models(birdnet = FieldModelFileState.Downloading(40, 80)))!!
        assertEquals("Bird model: Downloading 50%", banner.message)
        assertNull(banner.action)
    }

    @Test
    fun aFailedDownloadOffersRetry() {
        val banner = selectStartBanner(defaultChain, models(birdnet = FieldModelFileState.Failed("hash mismatch")))!!
        // The aggregated reason names each failed file.
        assertTrue(banner.message.startsWith("Bird model download failed. ") && "hash mismatch" in banner.message, banner.message)
        assertEquals(FieldStatusTone.PROBLEM, banner.tone)
        assertEquals(StartBannerAction.DownloadModel(FieldModelMemberIds.BIRDNET, "Retry"), banner.action)
    }

    @Test
    fun aSwitchedOffBirdModelIsNotNaggedAbout() {
        val birdsOff = editor.parseMembers("birdnet||0|0.25;yamnet||0|0.25;drone_head|yamnet|0|0.5")
        assertNull(selectStartBanner(birdsOff, models(birdnet = FieldModelFileState.Missing)))
    }

    @Test
    fun enabledDroneDetectionWithoutItsBundledModelIsReportedOnceBirdsAreReady() {
        val banner = selectStartBanner(droneOnChain, models(birdnet = ready, yamnet = FieldModelFileState.Missing))!!
        assertTrue(banner.message.startsWith("Drone detection model is not available on this phone"), banner.message)
        assertNull(banner.action)
    }

    @Test
    fun theBirdModelComesFirstInChainOrder() {
        val banner = selectStartBanner(droneOnChain, models(birdnet = FieldModelFileState.Missing, yamnet = FieldModelFileState.Missing))!!
        assertTrue(banner.message.startsWith("Bird model"), banner.message)
    }

    @Test
    fun anUnreadableChainPointsToSettings() {
        val banner = selectStartBanner(ClassifierChainParseResult.Invalid("bad json"), models(birdnet = ready))!!
        assertEquals(StartBannerAction.OpenSettings, banner.action)
        assertEquals(FieldStatusTone.PROBLEM, banner.tone)
    }
}
