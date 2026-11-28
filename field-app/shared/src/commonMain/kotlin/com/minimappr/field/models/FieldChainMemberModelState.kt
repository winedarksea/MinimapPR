package com.minimappr.field.models

/**
 * One manifest file's live state plus its storage use.
 * [bytesUsedOnDevice] is the length of the copy that resolved (any source);
 * [deletableBytes] counts this app's downloaded copy and partial download,
 * which is what `delete` would free.
 */
data class FieldModelFileStatus(
    val manifestFile: FieldModelManifestFile,
    val state: FieldModelFileState,
    val bytesUsedOnDevice: Long,
    val deletableBytes: Long,
)

/** A chain member's model readiness as shown in Settings. */
data class FieldChainMemberModelState(
    val manifest: FieldChainMemberModelManifest,
    val files: List<FieldModelFileStatus>,
) {
    val memberId: String get() = manifest.memberId

    /** Whole-member state; see [FieldModelStateAggregation.aggregate]. */
    val state: FieldModelFileState get() = FieldModelStateAggregation.aggregate(files)

    /** True when every file that is not ready has a download URL. */
    val downloadAvailable: Boolean
        get() = files.all { it.state is FieldModelFileState.Ready || it.manifestFile.downloadUrl != null }

    /** False means "not available on this phone": not bundled, not pushed, not downloadable. */
    val obtainable: Boolean get() = state is FieldModelFileState.Ready || downloadAvailable

    val bytesUsedOnDevice: Long get() = files.sumOf { it.bytesUsedOnDevice }
    val deletableBytes: Long get() = files.sumOf { it.deletableBytes }

    /** Bundled and pushed copies are never deleted by the app, so a member using only those has nothing to delete. */
    val canDelete: Boolean get() = deletableBytes > 0
}

/** Storage summed across members, for the Settings footer. */
fun List<FieldChainMemberModelState>.totalBytesUsedOnDevice(): Long = sumOf { it.bytesUsedOnDevice }

fun List<FieldChainMemberModelState>.totalDeletableBytes(): Long = sumOf { it.deletableBytes }

object FieldModelStateAggregation {
    /**
     * Precedence: any Failed > any Downloading (bytes summed, finished files
     * count at their full size) > any Verifying > any Missing > all Ready.
     * A ready member reports its first (model) file's source and the weakest
     * integrity across files, so an unpinned file is never hidden.
     */
    fun aggregate(files: List<FieldModelFileStatus>): FieldModelFileState {
        val states = files.map { it.state }
        val failures = files.filter { it.state is FieldModelFileState.Failed }
        if (failures.isNotEmpty()) {
            return FieldModelFileState.Failed(
                failures.joinToString("; ") { "${it.manifestFile.fileName}: ${(it.state as FieldModelFileState.Failed).reason}" },
            )
        }
        if (states.any { it is FieldModelFileState.Downloading }) return aggregateDownloading(files)
        if (states.any { it is FieldModelFileState.Verifying }) return FieldModelFileState.Verifying
        if (states.any { it is FieldModelFileState.Missing }) return FieldModelFileState.Missing
        val readyStates = states.map { it as FieldModelFileState.Ready }
        val weakestIntegrity = if (readyStates.any { it.integrity == FieldModelFileIntegrity.UNPINNED_PRESENT }) {
            FieldModelFileIntegrity.UNPINNED_PRESENT
        } else {
            FieldModelFileIntegrity.SHA256_VERIFIED
        }
        return FieldModelFileState.Ready(readyStates.first().source, weakestIntegrity)
    }

    private fun aggregateDownloading(files: List<FieldModelFileStatus>): FieldModelFileState.Downloading {
        var bytesSoFar = 0L
        var totalBytes: Long? = 0L
        var waitingFor: String? = null
        for (file in files) {
            val state = file.state
            val fileTotal: Long? = when (state) {
                is FieldModelFileState.Downloading -> {
                    bytesSoFar += state.bytesSoFar
                    waitingFor = waitingFor ?: state.waitingFor
                    state.totalBytes ?: file.manifestFile.sizeBytes
                }
                is FieldModelFileState.Verifying, is FieldModelFileState.Ready -> {
                    file.manifestFile.sizeBytes?.also { bytesSoFar += it }
                }
                else -> file.manifestFile.sizeBytes
            }
            totalBytes = if (totalBytes == null || fileTotal == null) null else totalBytes + fileTotal
        }
        return FieldModelFileState.Downloading(bytesSoFar, totalBytes, waitingFor)
    }
}
