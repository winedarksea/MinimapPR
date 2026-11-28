package com.minimappr.field.models

import java.io.File
import java.io.IOException
import java.io.InputStream

/** Model files shipped in the APK (Android `AssetManager`; a fake in tests). */
interface FieldBundledModelAssets {
    /** Changes whenever the installed APK changes, so an older extraction is never reused. */
    val bundleVersionTag: String

    fun contains(assetPath: String): Boolean

    fun open(assetPath: String): InputStream
}

/** A file's resolved state, its ready copy (if any) and its storage use. */
data class FieldModelFileResolution(
    val state: FieldModelFileState,
    val resolvedFile: FieldResolvedModelFile?,
    val bytesUsedOnDevice: Long,
    val deletableBytes: Long,
)

/**
 * Resolves one manifest file through bundled asset -> downloaded ->
 * externally pushed; the first copy that verifies wins. A copy that exists
 * but fails its pin is skipped (never used) and reported if nothing else is
 * ready, so a corrupt download cannot shadow a good pushed file.
 */
class FieldModelFileResolver(
    private val directories: FieldModelStoreDirectories,
    private val bundledAssets: FieldBundledModelAssets?,
    private val verificationCache: FieldModelVerificationCache,
    private val configuration: FieldModelStoreConfiguration,
) {
    private sealed interface CandidateCheck {
        data object Absent : CandidateCheck
        data class Accepted(val file: File, val integrity: FieldModelFileIntegrity) : CandidateCheck
        data class Rejected(val reason: String) : CandidateCheck
    }

    @Synchronized
    fun resolve(memberId: String, manifestFile: FieldModelManifestFile): FieldModelFileResolution {
        val rejections = mutableListOf<String>()
        val candidates: List<Pair<FieldModelFileSource, () -> CandidateCheck>> = listOf(
            FieldModelFileSource.BUNDLED_ASSET to { checkBundled(memberId, manifestFile) },
            FieldModelFileSource.DOWNLOADED to { checkFile(directories.downloadedFile(memberId, manifestFile.fileName), manifestFile) },
            FieldModelFileSource.EXTERNALLY_PUSHED to { checkFile(directories.externallyPushedFile(manifestFile.fileName), manifestFile) },
        )
        var accepted: FieldResolvedModelFile? = null
        for ((source, check) in candidates) {
            when (val result = check()) {
                is CandidateCheck.Accepted -> {
                    accepted = FieldResolvedModelFile(result.file.absolutePath, source, result.integrity, result.file.length())
                    break
                }
                is CandidateCheck.Rejected -> rejections += "${source.name.lowercase()} copy ${result.reason}"
                CandidateCheck.Absent -> Unit
            }
        }
        val deletableBytes = directories.downloadedFile(memberId, manifestFile.fileName).lengthIfFile() +
            directories.partialDownloadFile(memberId, manifestFile.fileName, configuration).lengthIfFile()
        val state = when {
            accepted != null -> FieldModelFileState.Ready(accepted.source, accepted.integrity)
            rejections.isNotEmpty() -> FieldModelFileState.Failed(rejections.joinToString("; "))
            else -> FieldModelFileState.Missing
        }
        return FieldModelFileResolution(state, accepted, accepted?.sizeBytes ?: 0L, deletableBytes)
    }

    /** Deletes extractions left by earlier APK installs. */
    @Synchronized
    fun pruneStaleBundledExtractions() {
        val currentTag = bundledAssets?.bundleVersionTag
        directories.bundledExtractionDirectory.listFiles()?.filter { it.name != currentTag }?.forEach { it.deleteRecursively() }
    }

    private fun checkBundled(memberId: String, manifestFile: FieldModelManifestFile): CandidateCheck {
        val assets = bundledAssets ?: return CandidateCheck.Absent
        val assetPath = "${configuration.bundledAssetDirectoryName}/$memberId/${manifestFile.fileName}"
        if (!assets.contains(assetPath)) return CandidateCheck.Absent
        val extracted = directories.bundledExtractedFile(assets.bundleVersionTag, memberId, manifestFile.fileName)
        if (!extracted.isFile) {
            try {
                extractAsset(assets, assetPath, extracted)
            } catch (failure: IOException) {
                return CandidateCheck.Rejected("could not be extracted: ${failure.message}")
            }
        }
        return checkFile(extracted, manifestFile)
    }

    private fun extractAsset(assets: FieldBundledModelAssets, assetPath: String, destination: File) {
        destination.parentFile?.mkdirs()
        val partial = File(destination.parentFile, destination.name + configuration.partialFileSuffix)
        assets.open(assetPath).use { input -> partial.outputStream().use { output -> input.copyTo(output, configuration.digestReadBufferBytes) } }
        if (!partial.renameTo(destination)) {
            partial.delete()
            throw IOException("rename to ${destination.absolutePath} failed")
        }
    }

    private fun checkFile(candidate: File, manifestFile: FieldModelManifestFile): CandidateCheck {
        if (!candidate.isFile) return CandidateCheck.Absent
        val expectedSize = manifestFile.sizeBytes
        val expectedSha256 = manifestFile.sha256Hex
        if (expectedSha256 == null) return CandidateCheck.Accepted(candidate, FieldModelFileIntegrity.UNPINNED_PRESENT)
        val actualSize = candidate.length()
        // Size first: a half-finished adb push is caught without hashing 72 MB.
        if (expectedSize != null && actualSize != expectedSize) {
            return CandidateCheck.Rejected("is $actualSize bytes, expected $expectedSize")
        }
        val actualSha256 = try {
            verificationCache.sha256Of(candidate)
        } catch (failure: IOException) {
            return CandidateCheck.Rejected("could not be read: ${failure.message}")
        }
        if (!actualSha256.equals(expectedSha256, ignoreCase = true)) return CandidateCheck.Rejected("SHA-256 mismatch")
        return CandidateCheck.Accepted(candidate, FieldModelFileIntegrity.SHA256_VERIFIED)
    }

    private fun File.lengthIfFile(): Long = if (isFile) length() else 0L
}
