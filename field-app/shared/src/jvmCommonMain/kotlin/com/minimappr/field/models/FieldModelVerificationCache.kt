package com.minimappr.field.models

import java.io.File
import java.io.IOException
import java.security.MessageDigest

/** Lowercase hex SHA-256 of a file, streamed so a 72 MB model never sits on the heap. */
fun sha256HexOfFile(file: File, readBufferBytes: Int): String {
    val digest = MessageDigest.getInstance("SHA-256")
    file.inputStream().use { input ->
        val buffer = ByteArray(readBufferBytes)
        while (true) {
            val read = input.read(buffer)
            if (read < 0) break
            digest.update(buffer, 0, read)
        }
    }
    return digest.digest().joinToString("") { byte -> (byte.toInt() and 0xff).toString(16).padStart(2, '0') }
}

/**
 * SHA-256 per (path, length, mtime), persisted so a pushed or downloaded 72 MB
 * model is hashed once rather than on every app start. A changed length or
 * mtime (a fresh `adb push`) invalidates the entry.
 */
class FieldModelVerificationCache(
    private val cacheFile: File,
    private val configuration: FieldModelStoreConfiguration,
) {
    private data class Entry(val lengthBytes: Long, val lastModifiedMilliseconds: Long, val sha256Hex: String)

    private val entriesByPath: MutableMap<String, Entry> = loadEntries()

    @Synchronized
    fun sha256Of(file: File): String {
        val path = file.absolutePath
        val length = file.length()
        val lastModified = file.lastModified()
        entriesByPath[path]?.let { entry ->
            if (entry.lengthBytes == length && entry.lastModifiedMilliseconds == lastModified) return entry.sha256Hex
        }
        val sha256Hex = sha256HexOfFile(file, configuration.digestReadBufferBytes)
        entriesByPath[path] = Entry(length, lastModified, sha256Hex)
        persist()
        return sha256Hex
    }

    /** Records a hash already computed (a download verified before its rename), so it is not hashed again. */
    @Synchronized
    fun record(file: File, sha256Hex: String) {
        entriesByPath[file.absolutePath] = Entry(file.length(), file.lastModified(), sha256Hex)
        persist()
    }

    @Synchronized
    fun forget(file: File) {
        if (entriesByPath.remove(file.absolutePath) != null) persist()
    }

    private fun loadEntries(): MutableMap<String, Entry> {
        val entries = mutableMapOf<String, Entry>()
        if (!cacheFile.isFile) return entries
        cacheFile.readLines().forEach { line ->
            val fields = line.split(FIELD_SEPARATOR)
            val length = fields.getOrNull(1)?.toLongOrNull()
            val lastModified = fields.getOrNull(2)?.toLongOrNull()
            val sha256Hex = fields.getOrNull(3)
            // A malformed line only costs a re-hash, so it is skipped rather than failing the store.
            if (fields.size == FIELD_COUNT && length != null && lastModified != null && sha256Hex != null) {
                entries[fields[0]] = Entry(length, lastModified, sha256Hex)
            }
        }
        return entries
    }

    private fun persist() {
        cacheFile.parentFile?.mkdirs()
        val text = entriesByPath.entries.joinToString("") { (path, entry) ->
            listOf(path, entry.lengthBytes, entry.lastModifiedMilliseconds, entry.sha256Hex).joinToString(FIELD_SEPARATOR) + "\n"
        }
        try {
            writeFileAtomically(cacheFile, text)
        } catch (failure: IOException) {
            // The cache is an optimisation: losing it means hashing again next start, never a wrong answer.
        }
    }

    private companion object {
        const val FIELD_SEPARATOR = "\t"
        const val FIELD_COUNT = 4
    }
}

/** Write-then-rename so a crash mid-write never leaves a truncated bookkeeping file. */
/** Where [writeFileAtomically] prepares [target]; a process killed in between leaves it behind. */
internal fun temporaryFileFor(target: File) = File(target.parentFile, target.name + ".tmp")

internal fun writeFileAtomically(target: File, text: String) {
    target.parentFile?.mkdirs()
    val temporary = temporaryFileFor(target)
    temporary.writeText(text)
    if (!temporary.renameTo(target)) {
        target.delete()
        if (!temporary.renameTo(target)) throw IOException("could not replace ${target.absolutePath}")
    }
}
