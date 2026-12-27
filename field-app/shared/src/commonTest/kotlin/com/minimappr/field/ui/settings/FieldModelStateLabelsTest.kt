package com.minimappr.field.ui.settings

import com.minimappr.field.models.FieldChainMemberModelState
import com.minimappr.field.models.FieldModelCatalog
import com.minimappr.field.models.FieldModelFileIntegrity
import com.minimappr.field.models.FieldModelFileSource
import com.minimappr.field.models.FieldModelFileState
import com.minimappr.field.models.FieldModelFileStatus
import com.minimappr.field.ui.theme.FieldStatusTone
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

class FieldModelStateLabelsTest {
    private fun birdnet(state: FieldModelFileState, deletableBytes: Long = 0) = FieldChainMemberModelState(
        FieldModelCatalog.birdnet,
        FieldModelCatalog.birdnet.files.map { FieldModelFileStatus(it, state, bytesUsedOnDevice = 0, deletableBytes = deletableBytes) },
    )

    /** YAMNet ships bundled with no download URL, so a missing copy cannot be fetched. */
    private fun yamnet(state: FieldModelFileState) = FieldChainMemberModelState(
        FieldModelCatalog.yamnet,
        FieldModelCatalog.yamnet.files.map { FieldModelFileStatus(it, state, bytesUsedOnDevice = 0, deletableBytes = 0) },
    )

    private fun ready(source: FieldModelFileSource) = FieldModelFileState.Ready(source, FieldModelFileIntegrity.SHA256_VERIFIED)

    @Test
    fun readyShowsItsSource() {
        assertEquals(FieldModelStateLabel(FieldModelStateKind.READY, "Ready", FieldStatusTone.OK), FieldModelStateLabels.stateLabel(birdnet(ready(FieldModelFileSource.DOWNLOADED))))
        assertEquals("Bundled with the app", FieldModelStateLabels.sourceText(yamnet(ready(FieldModelFileSource.BUNDLED_ASSET))))
        assertEquals("Downloaded", FieldModelStateLabels.sourceText(birdnet(ready(FieldModelFileSource.DOWNLOADED))))
        assertEquals("Copied onto the phone", FieldModelStateLabels.sourceText(birdnet(ready(FieldModelFileSource.EXTERNALLY_PUSHED))))
        assertNull(FieldModelStateLabels.sourceText(birdnet(FieldModelFileState.Missing)))
    }

    @Test
    fun missingDownloadableOffersDownloadWithItsSize() {
        val member = birdnet(FieldModelFileState.Missing)
        val label = FieldModelStateLabels.stateLabel(member)
        assertEquals(FieldModelStateKind.DOWNLOAD_AVAILABLE, label.kind)
        assertEquals("Not downloaded (80.3\u00A0MB)", label.text)
        assertEquals("80.3\u00A0MB", FieldModelStateLabels.sizeText(member))
        assertEquals(setOf(FieldModelAction.DOWNLOAD), FieldModelStateLabels.availableActions(member))
    }

    @Test
    fun missingWithoutDownloadIsNotAvailableOnThisPhone() {
        val label = FieldModelStateLabels.stateLabel(yamnet(FieldModelFileState.Missing))
        assertEquals(FieldModelStateKind.NOT_AVAILABLE_ON_THIS_PHONE, label.kind)
        assertEquals("Not available on this phone", label.text)
        assertEquals(emptySet(), FieldModelStateLabels.availableActions(yamnet(FieldModelFileState.Missing)))
        assertEquals(FieldModelStateKind.NOT_AVAILABLE_ON_THIS_PHONE, FieldModelStateLabels.stateLabel(null).kind, "member this build has no manifest for")
    }

    @Test
    fun downloadingShowsPercentAndCanBeCancelled() {
        val total = FieldModelCatalog.birdnet.expectedTotalBytes!!
        val member = FieldChainMemberModelState(
            FieldModelCatalog.birdnet,
            FieldModelCatalog.birdnet.files.map { FieldModelFileStatus(it, FieldModelFileState.Downloading(it.sizeBytes!! / 2, it.sizeBytes), 0, 0) },
        )
        assertEquals(total / 2, (member.state as FieldModelFileState.Downloading).bytesSoFar)
        assertEquals(FieldModelStateLabel(FieldModelStateKind.DOWNLOADING, "Downloading 50%", FieldStatusTone.NEUTRAL), FieldModelStateLabels.stateLabel(member))
        assertEquals(setOf(FieldModelAction.CANCEL_DOWNLOAD), FieldModelStateLabels.availableActions(member))
    }

    @Test
    fun queuedDownloadSaysWhatItWaitsFor() {
        val label = FieldModelStateLabels.stateLabel(birdnet(FieldModelFileState.Downloading(0, null, "waiting for Wi-Fi")))
        assertEquals(FieldModelStateLabel(FieldModelStateKind.WAITING_FOR_NETWORK, "Waiting for Wi\u2011Fi", FieldStatusTone.WARNING), label)
    }

    @Test
    fun failedShowsTheReasonAndOffersRetryAndDelete() {
        val member = birdnet(FieldModelFileState.Failed("SHA-256 mismatch"), deletableBytes = 10)
        val label = FieldModelStateLabels.stateLabel(member)
        assertEquals(FieldModelStateKind.FAILED, label.kind)
        assertEquals(FieldStatusTone.PROBLEM, label.tone)
        assertEquals(true, label.text.contains("SHA-256 mismatch"))
        assertEquals(setOf(FieldModelAction.DOWNLOAD, FieldModelAction.DELETE), FieldModelStateLabels.availableActions(member))
    }

    @Test
    fun onlyDownloadedCopiesCanBeDeleted() {
        assertEquals(setOf(FieldModelAction.DELETE), FieldModelStateLabels.availableActions(birdnet(ready(FieldModelFileSource.DOWNLOADED), deletableBytes = 1)))
        assertEquals(emptySet(), FieldModelStateLabels.availableActions(birdnet(ready(FieldModelFileSource.EXTERNALLY_PUSHED))))
    }

    @Test
    fun byteSizesUseDecimalUnits() {
        assertEquals("512\u00A0B", FieldByteSizeText.format(512))
        assertEquals("139.2\u00A0kB", FieldByteSizeText.format(139_214))
        assertEquals("16.1\u00A0MB", FieldByteSizeText.format(16_052_327))
        assertEquals("1.0\u00A0GB", FieldByteSizeText.format(1_000_000_000))
    }

    @Test
    fun sliderRangeSnapsToItsStepGrid() {
        val range = FieldSettingsSliderRange(0.05, 0.95, 0.05)
        assertEquals(17, range.interiorStepCount)
        assertEquals(0.05, range.snap(0.0))
        assertEquals(0.95, range.snap(2.0))
        assertEquals(0.5, range.snap(0.51), 1e-9)
    }
}
