package com.minimappr.field.models

import kotlinx.coroutines.flow.StateFlow

/** A ready model file a classifier can open by path. */
data class FieldResolvedModelFile(
    val absolutePath: String,
    val source: FieldModelFileSource,
    val integrity: FieldModelFileIntegrity,
    val sizeBytes: Long,
)

/**
 * Per-member model files: resolution (bundled asset -> downloaded ->
 * externally pushed), download, verification, storage accounting, delete.
 */
interface FieldModelStore {
    /** One entry per manifest member, in manifest order. */
    val members: StateFlow<List<FieldChainMemberModelState>>

    /** Downloads every file of [memberId] that is not ready yet. No-op for a member with nothing to download. */
    fun startDownload(memberId: String)

    /** Stops and discards in-progress downloads of [memberId]; already verified files stay. */
    fun cancelDownload(memberId: String)

    /** Removes this app's downloaded copies of [memberId]. Bundled and pushed copies are left alone. */
    suspend fun delete(memberId: String)

    /**
     * The verified copy of [fileName] for [memberId], or null when none is
     * ready. May hash the file on first sight (results are cached), so call
     * it off the main thread, e.g. from the classifier worker.
     */
    fun resolvedFile(memberId: String, fileName: String): FieldResolvedModelFile?
}
