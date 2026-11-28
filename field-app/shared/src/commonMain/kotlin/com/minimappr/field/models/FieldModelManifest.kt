package com.minimappr.field.models

/**
 * One file a chain member needs to run. [sizeBytes] and [sha256Hex] are null
 * only for bundled files whose pins integration has not filled yet; such a
 * file resolves as [FieldModelFileIntegrity.UNPINNED_PRESENT]. A file with a
 * [downloadUrl] must carry both pins: a download is never accepted unverified.
 */
data class FieldModelManifestFile(
    val fileName: String,
    val sizeBytes: Long?,
    val sha256Hex: String?,
    val downloadUrl: String?,
) {
    init {
        require(downloadUrl == null || (sizeBytes != null && sha256Hex != null)) {
            "$fileName: a downloadable file must pin its size and SHA-256"
        }
        require(sha256Hex == null || sha256Hex.length == SHA256_HEX_LENGTH) { "$fileName: SHA-256 must be $SHA256_HEX_LENGTH hex chars" }
    }

    val isPinned: Boolean get() = sha256Hex != null

    private companion object {
        const val SHA256_HEX_LENGTH = 64
    }
}

/** Licence and attribution shown next to a member in Settings and About. */
data class FieldModelLicence(
    /** SPDX identifier, or a short phrase when no SPDX id applies. */
    val licenceName: String,
    val attribution: String,
    /** Distribution caveat the owner must resolve before shipping outside the bench; null when none. */
    val distributionCaveat: String?,
)

/**
 * Model files for one classifier chain member. [memberId] must equal the
 * member id in the shared classifier-chain schema (see [FieldModelMemberIds]).
 */
data class FieldChainMemberModelManifest(
    val memberId: String,
    val displayName: String,
    val files: List<FieldModelManifestFile>,
    val licence: FieldModelLicence,
) {
    init {
        require(files.isNotEmpty()) { "$memberId: a member needs at least one file" }
        require(files.map { it.fileName }.toSet().size == files.size) { "$memberId: duplicate file names" }
    }

    fun file(fileName: String): FieldModelManifestFile? = files.firstOrNull { it.fileName == fileName }

    val expectedTotalBytes: Long? get() = files.map { it.sizeBytes }.let { sizes -> if (sizes.any { it == null }) null else sizes.sumOf { it!! } }
}
