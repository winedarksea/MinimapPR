package com.minimappr.field.models

import android.app.DownloadManager
import android.content.Context
import android.database.Cursor
import android.net.Uri
import java.io.File

/**
 * [FieldModelDownloader] on the system `DownloadManager`: it resumes with HTTP
 * ranges after network drops, keeps going while the app is not running, and
 * honours the metered-network choice. Destinations are in the app's external
 * files dir, which needs no storage permission.
 */
class AndroidDownloadManagerModelDownloader(context: Context) : FieldModelDownloader {
    private val downloadManager: DownloadManager = checkNotNull(context.getSystemService(DownloadManager::class.java)) {
        "DownloadManager unavailable"
    }

    override fun enqueue(request: FieldModelDownloadRequest): Long {
        val systemRequest = DownloadManager.Request(Uri.parse(request.url))
            .setDestinationUri(Uri.fromFile(File(request.destinationAbsolutePath)))
            .setTitle(request.title)
            .setAllowedOverMetered(request.allowOverMeteredNetwork)
            .setAllowedOverRoaming(request.allowOverMeteredNetwork)
            .setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE)
        return downloadManager.enqueue(systemRequest)
    }

    override fun progress(downloadId: Long): FieldModelDownloadProgress {
        val cursor = downloadManager.query(DownloadManager.Query().setFilterById(downloadId)) ?: return FieldModelDownloadProgress.Unknown
        return cursor.use { row ->
            if (!row.moveToFirst()) return@use FieldModelDownloadProgress.Unknown
            val bytesSoFar = row.longColumn(DownloadManager.COLUMN_BYTES_DOWNLOADED_SO_FAR)
            val totalBytes = row.longColumn(DownloadManager.COLUMN_TOTAL_SIZE_BYTES).takeIf { it > 0 }
            val reasonCode = row.intColumn(DownloadManager.COLUMN_REASON)
            when (row.intColumn(DownloadManager.COLUMN_STATUS)) {
                DownloadManager.STATUS_PENDING -> FieldModelDownloadProgress.Waiting("queued", bytesSoFar, totalBytes)
                DownloadManager.STATUS_RUNNING -> FieldModelDownloadProgress.Running(bytesSoFar, totalBytes)
                DownloadManager.STATUS_PAUSED -> FieldModelDownloadProgress.Waiting(pausedReasonText(reasonCode), bytesSoFar, totalBytes)
                DownloadManager.STATUS_SUCCESSFUL -> FieldModelDownloadProgress.Succeeded
                DownloadManager.STATUS_FAILED -> FieldModelDownloadProgress.Failed(failedReasonText(reasonCode))
                else -> FieldModelDownloadProgress.Unknown
            }
        }
    }

    /** `remove` stops the transfer and deletes the partial file. */
    override fun cancel(downloadId: Long) {
        downloadManager.remove(downloadId)
    }

    /** The store has already renamed the file away, so `remove` only drops the system record. */
    override fun release(downloadId: Long) {
        downloadManager.remove(downloadId)
    }

    private fun Cursor.longColumn(name: String): Long = getLong(getColumnIndexOrThrow(name))

    private fun Cursor.intColumn(name: String): Int = getInt(getColumnIndexOrThrow(name))

    private fun pausedReasonText(reasonCode: Int): String = when (reasonCode) {
        DownloadManager.PAUSED_QUEUED_FOR_WIFI -> "waiting for Wi-Fi"
        DownloadManager.PAUSED_WAITING_FOR_NETWORK -> "waiting for a network"
        DownloadManager.PAUSED_WAITING_TO_RETRY -> "waiting to retry"
        else -> "paused"
    }

    private fun failedReasonText(reasonCode: Int): String = when (reasonCode) {
        DownloadManager.ERROR_INSUFFICIENT_SPACE -> "not enough storage"
        DownloadManager.ERROR_DEVICE_NOT_FOUND -> "storage not available"
        DownloadManager.ERROR_CANNOT_RESUME -> "download could not resume"
        DownloadManager.ERROR_TOO_MANY_REDIRECTS -> "too many redirects"
        DownloadManager.ERROR_HTTP_DATA_ERROR -> "network data error"
        DownloadManager.ERROR_UNHANDLED_HTTP_CODE -> "unexpected server response"
        DownloadManager.ERROR_FILE_ERROR -> "file error"
        else -> if (reasonCode in HTTP_ERROR_STATUS_RANGE) "server returned HTTP $reasonCode" else "download failed (code $reasonCode)"
    }

    private companion object {
        /** DownloadManager reports HTTP failures by their status code in COLUMN_REASON. */
        val HTTP_ERROR_STATUS_RANGE = 400..599
    }
}
