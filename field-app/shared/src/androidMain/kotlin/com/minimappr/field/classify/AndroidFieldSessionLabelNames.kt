package com.minimappr.field.classify

import com.minimappr.field.models.FieldModelCatalog
import com.minimappr.field.models.FieldModelMemberIds
import com.minimappr.field.models.FieldModelStore
import java.io.File
import java.io.IOException

/**
 * Builds the label-space-aware [FieldSessionLabelNameLookup] from whichever
 * label files are Ready in the model store, without loading any model, so a
 * phone names the other phones' YAMNet / drone detections too. A missing or
 * malformed file leaves that space unnamed (rows then show `label <id>`).
 * Reads files and may hash on first sight: call off the main thread.
 */
fun loadFieldSessionLabelNameLookup(
    modelStore: FieldModelStore,
    birdnetLabels: BirdnetV3LabelTable? = loadBirdnetLabelTable(modelStore),
): FieldSessionLabelNameLookup {
    fun readyFile(memberId: String, fileName: String): File? = modelStore.resolvedFile(memberId, fileName)?.let { File(it.absolutePath) }
    val birdnetNames = birdnetLabels?.asNameLookup() ?: FieldSpeciesNameLookup.NONE
    val yamnetClassMap = readyFile(FieldModelMemberIds.YAMNET, FieldModelCatalog.YAMNET_CLASS_MAP_FILE_NAME)?.let { file ->
        readOrNull { file.bufferedReader().useLines { YamnetClassMap.parse(it) } }
    }
    val droneHeadLabels = readyFile(FieldModelMemberIds.DRONE_HEAD, FieldModelCatalog.DRONE_HEAD_METADATA_FILE_NAME)?.let { file ->
        readOrNull { readEmbeddingHeadLabels(file) }
    }
    return FieldSessionLabelNameLookup(birdnetNames, yamnetClassMap, droneHeadLabels)
}

/** The Ready BirdNET labels CSV, parsed (shared by names and the regional check); null when missing or malformed. */
fun loadBirdnetLabelTable(modelStore: FieldModelStore): BirdnetV3LabelTable? =
    modelStore.resolvedFile(FieldModelMemberIds.BIRDNET, FieldModelCatalog.BIRDNET_LABELS_FILE_NAME)
        ?.let { loadBirdnetV3LabelTable(File(it.absolutePath)) }

private fun <T> readOrNull(read: () -> T): T? = try {
    read()
} catch (unreadable: IOException) {
    null
} catch (malformed: IllegalArgumentException) {
    null
} catch (malformed: org.json.JSONException) {
    null
}
