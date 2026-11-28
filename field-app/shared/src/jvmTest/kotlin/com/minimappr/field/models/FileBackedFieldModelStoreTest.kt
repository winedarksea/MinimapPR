package com.minimappr.field.models

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.cancel
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue

@OptIn(ExperimentalCoroutinesApi::class)
class FileBackedFieldModelStoreTest {
    private val fixture = FieldModelStoreTestFixture()
    private val downloader = FakeModelDownloader()
    private var allowMetered = false
    private val memberId = fixture.downloadableMember.memberId

    private fun TestScope.newStore(storeScope: CoroutineScope = backgroundScope): FileBackedFieldModelStore {
        val cache = fixture.verificationCache()
        return FileBackedFieldModelStore(
            manifests = listOf(fixture.downloadableMember, fixture.bundledOnlyMember),
            directories = fixture.directories,
            resolver = fixture.resolver(cache),
            verificationCache = cache,
            pendingDownloads = fixture.pendingDownloads(),
            downloader = downloader,
            allowDownloadOverMeteredNetwork = { allowMetered },
            scope = storeScope,
            ioDispatcher = StandardTestDispatcher(testScheduler),
            configuration = fixture.configuration,
        ).also { it.start(); runCurrent() }
    }

    private fun FileBackedFieldModelStore.member(id: String = memberId) = members.value.single { it.memberId == id }

    private fun TestScope.pollOnce() = advanceTimeBy(fixture.configuration.downloadProgressPollIntervalMilliseconds + 1)

    @Test
    fun downloadMovesThroughDownloadingVerifyingToReady() = runTest {
        val store = newStore()
        assertEquals(FieldModelFileState.Missing, store.member().state)
        store.startDownload(memberId)
        runCurrent()
        assertIs<FieldModelFileState.Downloading>(store.member().state)
        assertEquals(2, downloader.requests.size)
        assertTrue(downloader.requests.values.none { it.allowOverMeteredNetwork })

        downloader.progressById[downloader.idFor(fixture.modelFile.fileName)] = FieldModelDownloadProgress.Running(10, fixture.modelBytes.size.toLong())
        pollOnce()
        assertEquals(10, (store.member().state as FieldModelFileState.Downloading).bytesSoFar)

        downloader.complete(fixture.modelFile.fileName, fixture.modelBytes)
        downloader.complete(fixture.labelsFile.fileName, fixture.labelsBytes)
        pollOnce()
        assertEquals(FieldModelFileState.Ready(FieldModelFileSource.DOWNLOADED, FieldModelFileIntegrity.SHA256_VERIFIED), store.member().state)
        assertEquals(2, downloader.releasedIds.size)
        val resolved = store.resolvedFile(memberId, fixture.modelFile.fileName)
        assertEquals(fixture.directories.downloadedFile(memberId, fixture.modelFile.fileName).absolutePath, resolved?.absolutePath)
        assertEquals((fixture.modelBytes.size + fixture.labelsBytes.size).toLong(), store.member().deletableBytes)
        assertTrue(fixture.pendingDownloads().all().isEmpty())
    }

    @Test
    fun meteredSettingIsReadAtEnqueue() = runTest {
        allowMetered = true
        val store = newStore()
        store.startDownload(memberId)
        runCurrent()
        assertTrue(downloader.requests.values.all { it.allowOverMeteredNetwork })
    }

    @Test
    fun waitingReasonSurfacesWhileQueuedForWifi() = runTest {
        val store = newStore()
        store.startDownload(memberId)
        runCurrent()
        downloader.progressById[downloader.idFor(fixture.modelFile.fileName)] = FieldModelDownloadProgress.Waiting("waiting for Wi-Fi", 0, null)
        pollOnce()
        assertEquals("waiting for Wi-Fi", (store.member().state as FieldModelFileState.Downloading).waitingFor)
    }

    @Test
    fun hashMismatchFailsAndDiscardsThePartialFile() = runTest {
        val store = newStore()
        store.startDownload(memberId)
        runCurrent()
        val tampered = fixture.modelBytes.copyOf().also { it[0] = (it[0] + 1).toByte() }
        downloader.complete(fixture.modelFile.fileName, tampered)
        pollOnce()
        val state = store.member().state
        assertIs<FieldModelFileState.Failed>(state)
        assertTrue(state.reason.contains("SHA-256"), state.reason)
        assertFalse(fixture.directories.partialDownloadFile(memberId, fixture.modelFile.fileName, fixture.configuration).exists())
        assertNull(store.resolvedFile(memberId, fixture.modelFile.fileName))
    }

    @Test
    fun downloaderFailureIsReported() = runTest {
        val store = newStore()
        store.startDownload(memberId)
        runCurrent()
        downloader.progressById[downloader.idFor(fixture.labelsFile.fileName)] = FieldModelDownloadProgress.Failed("not enough storage")
        pollOnce()
        assertEquals(FieldModelFileState.Failed("labels.csv: not enough storage"), store.member().state)
    }

    @Test
    fun cancelStopsTransfersAndReturnsToMissing() = runTest {
        val store = newStore()
        store.startDownload(memberId)
        runCurrent()
        store.cancelDownload(memberId)
        runCurrent()
        assertEquals(2, downloader.cancelledIds.size)
        assertEquals(FieldModelFileState.Missing, store.member().state)
        assertTrue(fixture.pendingDownloads().all().isEmpty())
    }

    @Test
    fun alreadyReadyFilesAreNotDownloadedAgain() = runTest {
        fixture.writePushed(fixture.modelFile.fileName, fixture.modelBytes)
        val store = newStore()
        store.startDownload(memberId)
        runCurrent()
        assertEquals(listOf(fixture.labelsFile.fileName + fixture.configuration.partialFileSuffix),
            downloader.requests.values.map { File(it.destinationAbsolutePath).name })
    }

    @Test
    fun deleteRemovesOnlyDownloadedCopies() = runTest {
        val pushed = fixture.writePushed(fixture.modelFile.fileName, fixture.modelBytes)
        val downloadedLabels = fixture.writeDownloaded(memberId, fixture.labelsFile.fileName, fixture.labelsBytes)
        fixture.bundle("drone_head", "head.onnx", byteArrayOf(9))
        val store = newStore()
        assertTrue(store.member().canDelete)
        assertFalse(store.member("drone_head").canDelete, "bundled copies cannot be deleted")

        store.delete(memberId)
        store.delete("drone_head")
        assertTrue(pushed.exists())
        assertFalse(downloadedLabels.exists())
        assertEquals(FieldModelFileState.Missing, store.member().state)
        assertEquals(fixture.modelBytes.size.toLong(), store.member().bytesUsedOnDevice)
        assertIs<FieldModelFileState.Ready>(store.member("drone_head").state)
    }

    @Test
    fun pendingDownloadIsReattachedAfterRestart() = runTest {
        val processBeforeRestart = CoroutineScope(backgroundScope.coroutineContext + Job())
        newStore(processBeforeRestart).startDownload(memberId)
        runCurrent()
        processBeforeRestart.cancel()
        downloader.complete(fixture.modelFile.fileName, fixture.modelBytes)
        downloader.complete(fixture.labelsFile.fileName, fixture.labelsBytes)
        // A second store over the same directories stands in for the process coming back.
        val restarted = newStore()
        pollOnce()
        assertIs<FieldModelFileState.Ready>(restarted.member().state)
    }

    @Test
    fun lostDownloadRecordFails() = runTest {
        val store = newStore()
        store.startDownload(memberId)
        runCurrent()
        downloader.progressById.remove(downloader.idFor(fixture.modelFile.fileName))
        pollOnce()
        assertIs<FieldModelFileState.Failed>(store.member().state)
    }
}
