package com.minimappr.field.models

/**
 * The download engine behind [FieldModelStore]: Android `DownloadManager` on
 * the phone (resumes over network drops and app restarts), a fake in tests.
 */
interface FieldModelDownloader {
    /** Starts a download to [FieldModelDownloadRequest.destinationAbsolutePath] (must not exist) and returns its id. */
    fun enqueue(request: FieldModelDownloadRequest): Long

    fun progress(downloadId: Long): FieldModelDownloadProgress

    /** Stops the download and deletes its partial file. */
    fun cancel(downloadId: Long)

    /** Forgets a finished download whose file the store has already moved away. */
    fun release(downloadId: Long)
}

data class FieldModelDownloadRequest(
    val url: String,
    val destinationAbsolutePath: String,
    /** Shown in the system download notification. */
    val title: String,
    /** From the user setting `allowModelDownloadOnMeteredNetwork`; false waits for Wi-Fi. */
    val allowOverMeteredNetwork: Boolean,
)

sealed interface FieldModelDownloadProgress {
    /** Queued or paused; [reason] says what it waits for. */
    data class Waiting(val reason: String, val bytesSoFar: Long, val totalBytes: Long?) : FieldModelDownloadProgress
    data class Running(val bytesSoFar: Long, val totalBytes: Long?) : FieldModelDownloadProgress
    data object Succeeded : FieldModelDownloadProgress
    data class Failed(val reason: String) : FieldModelDownloadProgress

    /** The engine has no record of this id (cleared by the user or the system). */
    data object Unknown : FieldModelDownloadProgress
}
