package com.minimappr.field.models

import java.io.File

/** Operational constants of the model store. */
data class FieldModelStoreConfiguration(
    /** DownloadManager has no push callback we can rely on across restarts; poll its row instead. */
    val downloadProgressPollIntervalMilliseconds: Long = 500,
    /** Suffix of an in-progress download or extraction; renamed only after verification. */
    val partialFileSuffix: String = ".part",
    val digestReadBufferBytes: Int = 1 shl 20,
    /** APK assets directory holding `<memberId>/<fileName>`. */
    val bundledAssetDirectoryName: String = "models",
    val verificationCacheFileName: String = "verified_model_hashes.tsv",
    val pendingDownloadsFileName: String = "pending_model_downloads.tsv",
)

/**
 * Where each source lives. The pushed directory is flat (`<dir>/<fileName>`),
 * exactly where `push_birdnet_model.sh` writes today; the others are
 * namespaced by member so two members never collide on a file name.
 */
data class FieldModelStoreDirectories(
    /** `getExternalFilesDir("models")` on Android; adb can write here. */
    val externallyPushedDirectory: File,
    /** `<dir>/<memberId>/<fileName>`; partial downloads sit beside the final file so the rename is atomic. */
    val downloadedDirectory: File,
    /** `<dir>/<bundleVersionTag>/<memberId>/<fileName>`; ONNX Runtime needs a path, not an asset stream. */
    val bundledExtractionDirectory: File,
    /** Verification cache and pending-download records. */
    val bookkeepingDirectory: File,
) {
    fun externallyPushedFile(fileName: String): File = File(externallyPushedDirectory, fileName)

    fun downloadedFile(memberId: String, fileName: String): File = File(File(downloadedDirectory, memberId), fileName)

    fun partialDownloadFile(memberId: String, fileName: String, configuration: FieldModelStoreConfiguration): File =
        File(File(downloadedDirectory, memberId), fileName + configuration.partialFileSuffix)

    fun bundledExtractedFile(bundleVersionTag: String, memberId: String, fileName: String): File =
        File(File(File(bundledExtractionDirectory, bundleVersionTag), memberId), fileName)
}
