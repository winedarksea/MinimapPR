package com.minimappr.field.models

import android.content.Context
import com.minimappr.field.FieldClassifierConfiguration
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import java.io.File

/** Directory names under the app's storage roots. */
data class AndroidFieldModelStoreDirectoryNames(
    /** Same directory `push_birdnet_model.sh` and `BirdnetV3OnnxClassifier` use today. */
    val externallyPushedDirectoryName: String = FieldClassifierConfiguration().modelDirectoryName,
    /** External (not internal) files dir: `DownloadManager` can only write to external storage. */
    val downloadedDirectoryName: String = "downloaded_models",
    val bundledExtractionDirectoryName: String = "bundled_models",
    val bookkeepingDirectoryName: String = "model_store",
)

object AndroidFieldModelStoreFactory {
    /** Builds the store and calls [FileBackedFieldModelStore.start]. */
    fun createAndStart(
        context: Context,
        allowDownloadOverMeteredNetwork: () -> Boolean,
        scope: CoroutineScope,
        manifests: List<FieldChainMemberModelManifest> = FieldModelCatalog.members,
        configuration: FieldModelStoreConfiguration = FieldModelStoreConfiguration(),
        directoryNames: AndroidFieldModelStoreDirectoryNames = AndroidFieldModelStoreDirectoryNames(),
    ): FileBackedFieldModelStore {
        val applicationContext = context.applicationContext
        val directories = FieldModelStoreDirectories(
            externallyPushedDirectory = externalFilesDirectory(applicationContext, directoryNames.externallyPushedDirectoryName),
            downloadedDirectory = externalFilesDirectory(applicationContext, directoryNames.downloadedDirectoryName),
            bundledExtractionDirectory = File(applicationContext.filesDir, directoryNames.bundledExtractionDirectoryName),
            bookkeepingDirectory = File(applicationContext.filesDir, directoryNames.bookkeepingDirectoryName),
        )
        val verificationCache = FieldModelVerificationCache(
            File(directories.bookkeepingDirectory, configuration.verificationCacheFileName),
            configuration,
        )
        val resolver = FieldModelFileResolver(directories, AndroidAssetBundledModelAssets(applicationContext), verificationCache, configuration)
        return FileBackedFieldModelStore(
            manifests = manifests,
            directories = directories,
            resolver = resolver,
            verificationCache = verificationCache,
            pendingDownloads = FieldPendingModelDownloads(File(directories.bookkeepingDirectory, configuration.pendingDownloadsFileName)),
            downloader = AndroidDownloadManagerModelDownloader(applicationContext),
            allowDownloadOverMeteredNetwork = allowDownloadOverMeteredNetwork,
            scope = scope,
            ioDispatcher = Dispatchers.IO,
            configuration = configuration,
        ).also { it.start() }
    }

    private fun externalFilesDirectory(context: Context, name: String): File =
        checkNotNull(context.getExternalFilesDir(name)) { "external files dir unavailable" }
}
