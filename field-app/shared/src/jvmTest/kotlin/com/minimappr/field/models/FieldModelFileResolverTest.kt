package com.minimappr.field.models

import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue

class FieldModelFileResolverTest {
    private val fixture = FieldModelStoreTestFixture()
    private val memberId = fixture.downloadableMember.memberId

    @Test
    fun missingWhenNoSourceHasTheFile() {
        val resolution = fixture.resolver().resolve(memberId, fixture.modelFile)
        assertEquals(FieldModelFileState.Missing, resolution.state)
        assertNull(resolution.resolvedFile)
    }

    @Test
    fun pushedFileAtTheExistingAdbLocationResolvesVerified() {
        val pushed = fixture.writePushed(fixture.modelFile.fileName, fixture.modelBytes)
        val resolution = fixture.resolver().resolve(memberId, fixture.modelFile)
        assertEquals(FieldModelFileState.Ready(FieldModelFileSource.EXTERNALLY_PUSHED, FieldModelFileIntegrity.SHA256_VERIFIED), resolution.state)
        assertEquals(pushed.absolutePath, resolution.resolvedFile?.absolutePath)
        assertEquals(0L, resolution.deletableBytes, "a pushed copy is never deletable")
    }

    @Test
    fun sourceOrderIsBundledThenDownloadedThenPushed() {
        fixture.writePushed(fixture.modelFile.fileName, fixture.modelBytes)
        fixture.writeDownloaded(memberId, fixture.modelFile.fileName, fixture.modelBytes)
        assertEquals(FieldModelFileSource.DOWNLOADED, fixture.resolver().resolve(memberId, fixture.modelFile).resolvedFile?.source)
        fixture.bundle(memberId, fixture.modelFile.fileName, fixture.modelBytes)
        val bundled = fixture.resolver().resolve(memberId, fixture.modelFile)
        assertEquals(FieldModelFileSource.BUNDLED_ASSET, bundled.resolvedFile?.source)
        assertTrue(File(bundled.resolvedFile!!.absolutePath).path.contains("bundled"))
        assertEquals(fixture.modelBytes.size.toLong(), bundled.deletableBytes, "the unused downloaded copy is still deletable")
    }

    @Test
    fun corruptHigherPriorityCopyIsSkippedNotUsed() {
        fixture.writeDownloaded(memberId, fixture.modelFile.fileName, "tampered weights!!!!".toByteArray())
        fixture.writePushed(fixture.modelFile.fileName, fixture.modelBytes)
        val resolution = fixture.resolver().resolve(memberId, fixture.modelFile)
        assertEquals(FieldModelFileSource.EXTERNALLY_PUSHED, resolution.resolvedFile?.source)
    }

    @Test
    fun failedWithReasonsWhenOnlyBadCopiesExist() {
        fixture.writeDownloaded(memberId, fixture.modelFile.fileName, "tampered weights!!!!".toByteArray())
        fixture.writePushed(fixture.modelFile.fileName, "short".toByteArray())
        val state = fixture.resolver().resolve(memberId, fixture.modelFile).state
        assertIs<FieldModelFileState.Failed>(state)
        assertTrue(state.reason.contains("downloaded copy SHA-256 mismatch"), state.reason)
        assertTrue(state.reason.contains("externally_pushed copy is 5 bytes"), state.reason)
    }

    @Test
    fun unpinnedBundledFileResolvesAsUnpinnedPresentAndIsExtractedOnce() {
        fixture.bundle("drone_head", "head.onnx", byteArrayOf(1, 2, 3))
        val resolver = fixture.resolver()
        val first = resolver.resolve("drone_head", fixture.unpinnedBundledFile)
        resolver.resolve("drone_head", fixture.unpinnedBundledFile)
        assertEquals(FieldModelFileState.Ready(FieldModelFileSource.BUNDLED_ASSET, FieldModelFileIntegrity.UNPINNED_PRESENT), first.state)
        assertEquals(1, fixture.bundledAssets.openCount)
        assertEquals(listOf<Byte>(1, 2, 3), File(first.resolvedFile!!.absolutePath).readBytes().toList())
    }

    @Test
    fun newApkReExtractsAndPrunesTheOldExtraction() {
        fixture.bundle("drone_head", "head.onnx", byteArrayOf(1))
        val resolver = fixture.resolver()
        val oldPath = resolver.resolve("drone_head", fixture.unpinnedBundledFile).resolvedFile!!.absolutePath
        fixture.bundledAssets.bundleVersionTag = "apk-2"
        fixture.bundle("drone_head", "head.onnx", byteArrayOf(2))
        resolver.pruneStaleBundledExtractions()
        val newResolved = resolver.resolve("drone_head", fixture.unpinnedBundledFile).resolvedFile!!
        assertFalse(File(oldPath).exists())
        assertEquals(listOf<Byte>(2), File(newResolved.absolutePath).readBytes().toList())
    }

    @Test
    fun verificationCacheSurvivesRestartAndInvalidatesOnChange() {
        val pushed = fixture.writePushed(fixture.modelFile.fileName, fixture.modelBytes)
        assertEquals(fixture.modelFile.sha256Hex, fixture.verificationCache().sha256Of(pushed))
        val reloaded = fixture.verificationCache()
        // Corrupt the bytes without changing length or mtime: a cache hit proves no re-hash happened.
        val lastModified = pushed.lastModified()
        pushed.writeBytes(ByteArray(fixture.modelBytes.size))
        pushed.setLastModified(lastModified)
        assertEquals(fixture.modelFile.sha256Hex, reloaded.sha256Of(pushed))
        pushed.setLastModified(lastModified + 10_000)
        assertEquals(sha256HexOf(ByteArray(fixture.modelBytes.size)), reloaded.sha256Of(pushed))
    }
}
