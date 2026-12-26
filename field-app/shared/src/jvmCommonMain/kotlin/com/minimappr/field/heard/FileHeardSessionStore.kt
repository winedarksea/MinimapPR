package com.minimappr.field.heard

import com.minimappr.field.models.writeFileAtomically
import java.io.File
import java.io.IOException

/** One small text file, replaced by each run. */
class FileHeardSessionStore(private val file: File) : HeardSessionStore {
    override fun load(): String? = if (file.exists()) file.readText() else null

    override fun save(text: String) = writeFileAtomically(file, text)

    override fun clear() {
        if (!file.delete() && file.exists()) throw IOException("could not delete ${file.absolutePath}")
    }
}
