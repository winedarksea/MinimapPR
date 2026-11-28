package com.minimappr.field.models

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class FieldModelStateAggregationTest {
    private val pinnedSha256Hex = "a".repeat(64)
    private val modelFile = FieldModelManifestFile("model.onnx", 1_000, pinnedSha256Hex, "https://example.invalid/model")
    private val labelsFile = FieldModelManifestFile("labels.csv", 100, pinnedSha256Hex, "https://example.invalid/labels")
    private val licence = FieldModelLicence("Apache-2.0", "test", distributionCaveat = null)
    private val manifest = FieldChainMemberModelManifest("member", "Member", listOf(modelFile, labelsFile), licence)

    private fun member(modelState: FieldModelFileState, labelsState: FieldModelFileState, modelDeletable: Long = 0) =
        FieldChainMemberModelState(
            manifest,
            listOf(
                FieldModelFileStatus(modelFile, modelState, bytesUsedOnDevice = 1_000, deletableBytes = modelDeletable),
                FieldModelFileStatus(labelsFile, labelsState, bytesUsedOnDevice = 100, deletableBytes = 0),
            ),
        )

    private val verifiedDownload = FieldModelFileState.Ready(FieldModelFileSource.DOWNLOADED, FieldModelFileIntegrity.SHA256_VERIFIED)

    @Test
    fun failureWinsAndNamesTheFile() {
        val state = member(FieldModelFileState.Failed("SHA-256 mismatch"), FieldModelFileState.Downloading(5, 100)).state
        assertEquals(FieldModelFileState.Failed("model.onnx: SHA-256 mismatch"), state)
    }

    @Test
    fun downloadingSumsBytesAndCountsFinishedFilesAtFullSize() {
        val state = member(FieldModelFileState.Downloading(400, 1_000, "waiting for Wi-Fi"), verifiedDownload).state
        assertEquals(FieldModelFileState.Downloading(500, 1_100, "waiting for Wi-Fi"), state)
    }

    @Test
    fun verifyingThenMissingThenReadyPrecedence() {
        assertEquals(FieldModelFileState.Verifying, member(FieldModelFileState.Verifying, FieldModelFileState.Missing).state)
        assertEquals(FieldModelFileState.Missing, member(verifiedDownload, FieldModelFileState.Missing).state)
        assertEquals(verifiedDownload, member(verifiedDownload, verifiedDownload).state)
    }

    @Test
    fun readyReportsTheModelFileSourceAndTheWeakestIntegrity() {
        val unpinnedBundled = FieldModelFileState.Ready(FieldModelFileSource.BUNDLED_ASSET, FieldModelFileIntegrity.UNPINNED_PRESENT)
        val pushed = FieldModelFileState.Ready(FieldModelFileSource.EXTERNALLY_PUSHED, FieldModelFileIntegrity.SHA256_VERIFIED)
        assertEquals(
            FieldModelFileState.Ready(FieldModelFileSource.EXTERNALLY_PUSHED, FieldModelFileIntegrity.UNPINNED_PRESENT),
            member(pushed, unpinnedBundled).state,
        )
    }

    @Test
    fun accountingSumsPerMemberAndAcrossMembers() {
        val first = member(verifiedDownload, verifiedDownload, modelDeletable = 1_000)
        val second = member(FieldModelFileState.Missing, FieldModelFileState.Missing)
        assertEquals(1_100, first.bytesUsedOnDevice)
        assertTrue(first.canDelete)
        assertFalse(second.canDelete)
        assertEquals(2_200, listOf(first, second).totalBytesUsedOnDevice())
        assertEquals(1_000, listOf(first, second).totalDeletableBytes())
    }

    @Test
    fun memberWithoutDownloadUrlAndNoCopyIsNotObtainable() {
        val bundledOnly = FieldModelManifestFile("head.onnx", sizeBytes = null, sha256Hex = null, downloadUrl = null)
        val state = FieldChainMemberModelState(
            FieldChainMemberModelManifest("head", "Head", listOf(bundledOnly), licence),
            listOf(FieldModelFileStatus(bundledOnly, FieldModelFileState.Missing, 0, 0)),
        )
        assertFalse(state.downloadAvailable)
        assertFalse(state.obtainable)
        assertNull(state.manifest.expectedTotalBytes)
    }

    @Test
    fun downloadableFileMustBePinned() {
        assertFailsWith<IllegalArgumentException> { FieldModelManifestFile("x.onnx", null, null, "https://example.invalid/x") }
    }
}
