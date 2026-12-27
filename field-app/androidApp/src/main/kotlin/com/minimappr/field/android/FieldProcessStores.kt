package com.minimappr.field.android

import android.content.Context
import com.minimappr.field.FieldAppConfiguration
import com.minimappr.field.models.AndroidFieldModelStoreFactory
import com.minimappr.field.models.FileBackedFieldModelStore
import com.minimappr.field.settings.AndroidFieldUserSettingsStoreFactory
import com.minimappr.field.settings.FieldSettingsValidator
import com.minimappr.field.settings.FieldUserSettingsStore
import com.minimappr.field.settings.RustBackedFieldSettingsValidator
import com.minimappr.field.settings.RustFieldClassifierChainDefaults
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/** The settings (K2) and model (K1) stores, one of each per process. */
class FieldProcessStores(
    val settingsStore: FieldUserSettingsStore,
    /** The validator [settingsStore] uses; Settings draws slider ranges from it. */
    val settingsValidator: FieldSettingsValidator,
    val modelStore: FileBackedFieldModelStore,
)

/**
 * Opens the stores once per process: the activity (Settings, launches built
 * from settings) and the foreground service (model availability only; it
 * never reads launch values from settings) share them. DataStore allows one
 * instance per file per process, and two model stores would poll the same
 * downloads twice.
 */
object FieldProcessStoreHolder {
    private val processScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val openMutex = Mutex()

    @Volatile
    private var stores: FieldProcessStores? = null

    /**
     * Opening touches disk (external-files dirs, bookkeeping files, package
     * info) and the Rust library, and the activity calls this from the main
     * thread, so the open runs on the IO dispatcher.
     */
    suspend fun stores(context: Context, configuration: FieldAppConfiguration): FieldProcessStores =
        stores ?: openMutex.withLock {
            stores ?: withContext(Dispatchers.IO) { open(context.applicationContext, configuration) }.also { stores = it }
        }

    private suspend fun open(applicationContext: Context, configuration: FieldAppConfiguration): FieldProcessStores {
        val validator = RustBackedFieldSettingsValidator(configuration.identity)
        val settingsStore = AndroidFieldUserSettingsStoreFactory.open(
            applicationContext, configuration.identity, RustFieldClassifierChainDefaults, validator,
        )
        val modelStore = AndroidFieldModelStoreFactory.createAndStart(
            applicationContext,
            allowDownloadOverMeteredNetwork = { settingsStore.settings.value.device.allowModelDownloadOnMeteredNetwork },
            scope = processScope,
        )
        FieldHeardSessionHolder.keeper(applicationContext).restore()
        return FieldProcessStores(settingsStore, validator, modelStore)
    }
}
