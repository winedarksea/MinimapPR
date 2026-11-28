package com.minimappr.field.classify

import com.minimappr.field.models.FieldModelStore

/**
 * The files one chain member needs, re-resolved on every ask so a model
 * downloaded or pushed mid-run is picked up. A file that is not Ready in
 * the model store resolves to null: the member is "not available" and the
 * status names the file; nothing is substituted.
 */
class FieldChainMemberModelFiles(
    val memberId: String,
    val fileNames: List<String>,
    private val resolveAbsolutePath: (memberId: String, fileName: String) -> String?,
) {
    /** `<member>/<file>` for each file that is not ready. */
    fun missingFileDescriptions(): List<String> =
        fileNames.filter { resolveAbsolutePath(memberId, it) == null }.map { "$memberId/$it" }

    /** File name → absolute path, or null when any file is not ready. */
    fun resolvedAbsolutePaths(): Map<String, String>? {
        val resolved = fileNames.associateWith { resolveAbsolutePath(memberId, it) }
        if (resolved.values.any { it == null }) return null
        return resolved.mapValues { checkNotNull(it.value) }
    }

    companion object {
        /** Ready files from K1's store (bundled asset → downloaded → externally pushed, hash-checked). */
        fun fromModelStore(store: FieldModelStore, memberId: String, fileNames: List<String>) =
            FieldChainMemberModelFiles(memberId, fileNames) { member, file -> store.resolvedFile(member, file)?.absolutePath }
    }
}
