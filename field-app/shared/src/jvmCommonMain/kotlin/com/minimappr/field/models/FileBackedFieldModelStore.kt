package com.minimappr.field.models

import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.IOException

/**
 * [FieldModelStore] over plain files: resolution by [FieldModelFileResolver],
 * transfers by a [FieldModelDownloader], live per-file states overlaid while
 * a transfer is downloading, verifying or has failed.
 *
 * Call [start] once: it re-attaches downloads that outlived the process and
 * publishes the first resolved state (which may hash pushed files once).
 */
class FileBackedFieldModelStore(
    private val manifests: List<FieldChainMemberModelManifest>,
    private val directories: FieldModelStoreDirectories,
    private val resolver: FieldModelFileResolver,
    private val verificationCache: FieldModelVerificationCache,
    private val pendingDownloads: FieldPendingModelDownloads,
    private val downloader: FieldModelDownloader,
    /** Read at enqueue time; K2's `allowModelDownloadOnMeteredNetwork` setting. */
    private val allowDownloadOverMeteredNetwork: () -> Boolean,
    private val scope: CoroutineScope,
    private val ioDispatcher: CoroutineDispatcher,
    private val configuration: FieldModelStoreConfiguration,
) : FieldModelStore {
    private data class FileKey(val memberId: String, val fileName: String)

    private val stateMutex = Mutex()
    private val liveTransferStates = mutableMapOf<FileKey, FieldModelFileState>()
    private val pollJobsByMember = mutableMapOf<String, Job>()

    private val mutableMembers = MutableStateFlow(manifests.map { manifest ->
        FieldChainMemberModelState(manifest, manifest.files.map { FieldModelFileStatus(it, FieldModelFileState.Missing, 0L, 0L) })
    })
    override val members: StateFlow<List<FieldChainMemberModelState>> = mutableMembers.asStateFlow()

    fun start(): Job = scope.launch(ioDispatcher) {
        resolver.pruneStaleBundledExtractions()
        stateMutex.withLock {
            pendingDownloads.all().forEach { liveTransferStates[FileKey(it.memberId, it.fileName)] = FieldModelFileState.Downloading(0L, null) }
            publishLocked()
        }
        pendingDownloads.all().map { it.memberId }.distinct().forEach(::ensurePolling)
    }

    /** Re-resolves every file (after an external change such as an adb push). */
    suspend fun refresh() = withContext(ioDispatcher) { stateMutex.withLock { publishLocked() } }

    override fun startDownload(memberId: String) {
        val manifest = manifestFor(memberId)
        scope.launch(ioDispatcher) {
            stateMutex.withLock {
                manifest.files.forEach { file -> enqueueIfNeededLocked(memberId, file) }
                publishLocked()
            }
            ensurePolling(memberId)
        }
    }

    override fun cancelDownload(memberId: String) {
        manifestFor(memberId)
        scope.launch(ioDispatcher) { stateMutex.withLock { cancelPendingLocked(memberId); publishLocked() } }
    }

    override suspend fun delete(memberId: String) {
        val manifest = manifestFor(memberId)
        withContext(ioDispatcher) {
            stateMutex.withLock {
                cancelPendingLocked(memberId)
                manifest.files.forEach { file ->
                    val downloaded = directories.downloadedFile(memberId, file.fileName)
                    verificationCache.forget(downloaded)
                    downloaded.delete()
                    liveTransferStates.remove(FileKey(memberId, file.fileName))
                }
                publishLocked()
            }
        }
    }

    override fun resolvedFile(memberId: String, fileName: String): FieldResolvedModelFile? {
        val manifestFile = manifests.firstOrNull { it.memberId == memberId }?.file(fileName) ?: return null
        return resolver.resolve(memberId, manifestFile).resolvedFile
    }

    private fun manifestFor(memberId: String): FieldChainMemberModelManifest =
        requireNotNull(manifests.firstOrNull { it.memberId == memberId }) { "unknown model member $memberId" }

    private fun enqueueIfNeededLocked(memberId: String, file: FieldModelManifestFile) {
        val url = file.downloadUrl ?: return
        if (pendingDownloads.find(memberId, file.fileName) != null) return
        if (resolver.resolve(memberId, file).state is FieldModelFileState.Ready) return
        val key = FileKey(memberId, file.fileName)
        val partial = directories.partialDownloadFile(memberId, file.fileName, configuration)
        partial.parentFile?.mkdirs()
        partial.delete()
        val request = FieldModelDownloadRequest(url, partial.absolutePath, file.fileName, allowDownloadOverMeteredNetwork())
        val downloadId = try {
            downloader.enqueue(request)
        } catch (failure: IllegalArgumentException) {
            liveTransferStates[key] = FieldModelFileState.Failed("download could not start: ${failure.message}")
            return
        } catch (failure: SecurityException) {
            liveTransferStates[key] = FieldModelFileState.Failed("download could not start: ${failure.message}")
            return
        }
        pendingDownloads.add(FieldPendingModelDownload(memberId, file.fileName, downloadId))
        liveTransferStates[key] = FieldModelFileState.Downloading(0L, file.sizeBytes)
    }

    private fun cancelPendingLocked(memberId: String) {
        pendingDownloads.forMember(memberId).forEach { pending ->
            downloader.cancel(pending.downloadId)
            pendingDownloads.remove(pending)
            directories.partialDownloadFile(memberId, pending.fileName, configuration).delete()
            liveTransferStates.remove(FileKey(memberId, pending.fileName))
        }
    }

    private fun ensurePolling(memberId: String) {
        synchronized(pollJobsByMember) {
            if (pollJobsByMember[memberId]?.isActive == true) return
            pollJobsByMember[memberId] = scope.launch(ioDispatcher) { pollUntilSettled(memberId) }
        }
    }

    private suspend fun pollUntilSettled(memberId: String) {
        while (true) {
            val stillPending = stateMutex.withLock {
                pendingDownloads.forMember(memberId).forEach { pending -> applyProgressLocked(pending, downloader.progress(pending.downloadId)) }
                publishLocked()
                val anyPending = pendingDownloads.forMember(memberId).isNotEmpty()
                // Deregister under the state lock: a download enqueued after
                // this check must find no live poller and start its own (the
                // job stays isActive for a moment after this returns).
                if (!anyPending) synchronized(pollJobsByMember) { pollJobsByMember.remove(memberId) }
                anyPending
            }
            if (!stillPending) return
            delay(configuration.downloadProgressPollIntervalMilliseconds)
        }
    }

    private fun applyProgressLocked(pending: FieldPendingModelDownload, progress: FieldModelDownloadProgress) {
        val key = FileKey(pending.memberId, pending.fileName)
        when (progress) {
            is FieldModelDownloadProgress.Waiting ->
                liveTransferStates[key] = FieldModelFileState.Downloading(progress.bytesSoFar, progress.totalBytes, progress.reason)
            is FieldModelDownloadProgress.Running ->
                liveTransferStates[key] = FieldModelFileState.Downloading(progress.bytesSoFar, progress.totalBytes)
            FieldModelDownloadProgress.Succeeded -> {
                liveTransferStates[key] = FieldModelFileState.Verifying
                // Show Verifying while a 72 MB file is hashed.
                publishLocked()
                finishVerifiedDownloadLocked(pending, key)
            }
            is FieldModelDownloadProgress.Failed -> abandonDownloadLocked(pending, key, progress.reason)
            FieldModelDownloadProgress.Unknown -> abandonDownloadLocked(pending, key, "the download record was lost")
        }
    }

    private fun finishVerifiedDownloadLocked(pending: FieldPendingModelDownload, key: FileKey) {
        val manifestFile = manifestFor(pending.memberId).file(pending.fileName) ?: return abandonDownloadLocked(pending, key, "not in manifest")
        val partial = directories.partialDownloadFile(pending.memberId, pending.fileName, configuration)
        val failure = verifyDownloadedFile(partial, manifestFile)
        if (failure != null) return abandonDownloadLocked(pending, key, failure)
        val sha256Hex = checkNotNull(manifestFile.sha256Hex)
        val destination = directories.downloadedFile(pending.memberId, pending.fileName)
        destination.delete()
        if (!partial.renameTo(destination)) return abandonDownloadLocked(pending, key, "could not move the verified file into place")
        verificationCache.record(destination, sha256Hex)
        downloader.release(pending.downloadId)
        pendingDownloads.remove(pending)
        liveTransferStates.remove(key)
    }

    /** Null when the partial file matches its pin, else the reason it does not. */
    private fun verifyDownloadedFile(partial: java.io.File, manifestFile: FieldModelManifestFile): String? {
        if (!partial.isFile) return "downloaded file is missing"
        val expectedSize = checkNotNull(manifestFile.sizeBytes)
        if (partial.length() != expectedSize) return "downloaded ${partial.length()} bytes, expected $expectedSize"
        val actualSha256 = try {
            sha256HexOfFile(partial, configuration.digestReadBufferBytes)
        } catch (failure: IOException) {
            return "downloaded file could not be read: ${failure.message}"
        }
        return if (actualSha256.equals(manifestFile.sha256Hex, ignoreCase = true)) null else "downloaded file failed its SHA-256 check"
    }

    private fun abandonDownloadLocked(pending: FieldPendingModelDownload, key: FileKey, reason: String) {
        downloader.release(pending.downloadId)
        pendingDownloads.remove(pending)
        directories.partialDownloadFile(pending.memberId, pending.fileName, configuration).delete()
        liveTransferStates[key] = FieldModelFileState.Failed(reason)
    }

    private fun publishLocked() {
        mutableMembers.value = manifests.map { manifest ->
            FieldChainMemberModelState(
                manifest,
                manifest.files.map { file ->
                    val resolution = resolver.resolve(manifest.memberId, file)
                    val liveState = liveTransferStates[FileKey(manifest.memberId, file.fileName)]
                    FieldModelFileStatus(file, liveState ?: resolution.state, resolution.bytesUsedOnDevice, resolution.deletableBytes)
                },
            )
        }
    }
}
