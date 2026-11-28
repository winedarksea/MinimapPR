package com.minimappr.field.models

import java.io.File

/** One file being fetched by the downloader. */
data class FieldPendingModelDownload(val memberId: String, val fileName: String, val downloadId: Long)

/**
 * Downloader ids persisted across process death, so a DownloadManager
 * transfer that kept running while the app was gone is picked up again.
 */
class FieldPendingModelDownloads(private val recordFile: File) {
    private val pending: MutableList<FieldPendingModelDownload> = load()

    @Synchronized
    fun all(): List<FieldPendingModelDownload> = pending.toList()

    @Synchronized
    fun forMember(memberId: String): List<FieldPendingModelDownload> = pending.filter { it.memberId == memberId }

    @Synchronized
    fun find(memberId: String, fileName: String): FieldPendingModelDownload? =
        pending.firstOrNull { it.memberId == memberId && it.fileName == fileName }

    @Synchronized
    fun add(download: FieldPendingModelDownload) {
        pending.removeAll { it.memberId == download.memberId && it.fileName == download.fileName }
        pending.add(download)
        persist()
    }

    @Synchronized
    fun remove(download: FieldPendingModelDownload) {
        if (pending.remove(download)) persist()
    }

    private fun load(): MutableList<FieldPendingModelDownload> {
        if (!recordFile.isFile) return mutableListOf()
        return recordFile.readLines().mapNotNull { line ->
            val fields = line.split(FIELD_SEPARATOR)
            val downloadId = fields.getOrNull(2)?.toLongOrNull()
            if (fields.size == FIELD_COUNT && downloadId != null) FieldPendingModelDownload(fields[0], fields[1], downloadId) else null
        }.toMutableList()
    }

    private fun persist() {
        writeFileAtomically(
            recordFile,
            pending.joinToString("") { listOf(it.memberId, it.fileName, it.downloadId).joinToString(FIELD_SEPARATOR) + "\n" },
        )
    }

    private companion object {
        const val FIELD_SEPARATOR = "\t"
        const val FIELD_COUNT = 3
    }
}
