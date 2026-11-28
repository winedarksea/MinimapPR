package com.minimappr.field.models

import java.io.ByteArrayInputStream
import java.io.File
import java.io.FileNotFoundException
import java.io.InputStream
import java.nio.file.Files
import java.security.MessageDigest

internal fun sha256HexOf(bytes: ByteArray): String =
    MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { (it.toInt() and 0xff).toString(16).padStart(2, '0') }

/** Temp-dir layout plus small pinned test files standing in for real models. */
internal class FieldModelStoreTestFixture {
    val root: File = Files.createTempDirectory("field_model_store").toFile()
    val configuration = FieldModelStoreConfiguration(downloadProgressPollIntervalMilliseconds = 100, digestReadBufferBytes = 7)
    val directories = FieldModelStoreDirectories(
        externallyPushedDirectory = File(root, "pushed"),
        downloadedDirectory = File(root, "downloaded"),
        bundledExtractionDirectory = File(root, "bundled"),
        bookkeepingDirectory = File(root, "bookkeeping"),
    )

    val modelBytes = "pinned model weights".toByteArray()
    val labelsBytes = "row,label\n0,robin\n".toByteArray()
    val modelFile = FieldModelManifestFile("model.onnx", modelBytes.size.toLong(), sha256HexOf(modelBytes), "https://example.invalid/model.onnx")
    val labelsFile = FieldModelManifestFile("labels.csv", labelsBytes.size.toLong(), sha256HexOf(labelsBytes), "https://example.invalid/labels.csv")
    val licence = FieldModelLicence("Apache-2.0", "test attribution", distributionCaveat = null)
    val downloadableMember = FieldChainMemberModelManifest("birdnet", "Birds", listOf(modelFile, labelsFile), licence)
    val unpinnedBundledFile = FieldModelManifestFile("head.onnx", sizeBytes = null, sha256Hex = null, downloadUrl = null)
    val bundledOnlyMember = FieldChainMemberModelManifest("drone_head", "Drone head", listOf(unpinnedBundledFile), licence)

    val bundledAssets = FakeBundledModelAssets()

    fun verificationCache() = FieldModelVerificationCache(File(directories.bookkeepingDirectory, configuration.verificationCacheFileName), configuration)

    fun pendingDownloads() = FieldPendingModelDownloads(File(directories.bookkeepingDirectory, configuration.pendingDownloadsFileName))

    fun resolver(cache: FieldModelVerificationCache = verificationCache()) =
        FieldModelFileResolver(directories, bundledAssets, cache, configuration)

    fun writePushed(fileName: String, bytes: ByteArray): File =
        directories.externallyPushedFile(fileName).also { it.parentFile.mkdirs(); it.writeBytes(bytes) }

    fun writeDownloaded(memberId: String, fileName: String, bytes: ByteArray): File =
        directories.downloadedFile(memberId, fileName).also { it.parentFile.mkdirs(); it.writeBytes(bytes) }

    fun bundle(memberId: String, fileName: String, bytes: ByteArray) {
        bundledAssets.assetsByPath["${configuration.bundledAssetDirectoryName}/$memberId/$fileName"] = bytes
    }
}

internal class FakeBundledModelAssets : FieldBundledModelAssets {
    val assetsByPath = mutableMapOf<String, ByteArray>()
    var openCount = 0
    override var bundleVersionTag: String = "apk-1"

    override fun contains(assetPath: String): Boolean = assetPath in assetsByPath

    override fun open(assetPath: String): InputStream {
        openCount++
        return ByteArrayInputStream(assetsByPath[assetPath] ?: throw FileNotFoundException(assetPath))
    }
}

/** Downloader whose transfers the test drives by hand. */
internal class FakeModelDownloader : FieldModelDownloader {
    val requests = mutableMapOf<Long, FieldModelDownloadRequest>()
    val progressById = mutableMapOf<Long, FieldModelDownloadProgress>()
    val cancelledIds = mutableListOf<Long>()
    val releasedIds = mutableListOf<Long>()
    private var nextId = 1L

    override fun enqueue(request: FieldModelDownloadRequest): Long {
        val id = nextId++
        requests[id] = request
        progressById[id] = FieldModelDownloadProgress.Waiting("queued", 0, null)
        return id
    }

    override fun progress(downloadId: Long): FieldModelDownloadProgress = progressById[downloadId] ?: FieldModelDownloadProgress.Unknown

    override fun cancel(downloadId: Long) {
        cancelledIds += downloadId
        requests[downloadId]?.let { File(it.destinationAbsolutePath).delete() }
        progressById.remove(downloadId)
    }

    override fun release(downloadId: Long) {
        releasedIds += downloadId
        progressById.remove(downloadId)
    }

    fun idFor(fileName: String): Long = requests.entries.single { File(it.value.destinationAbsolutePath).name.startsWith(fileName) }.key

    /** Writes [bytes] where the request asked and reports success. */
    fun complete(fileName: String, bytes: ByteArray) {
        val id = idFor(fileName)
        File(requests.getValue(id).destinationAbsolutePath).writeBytes(bytes)
        progressById[id] = FieldModelDownloadProgress.Succeeded
    }
}
