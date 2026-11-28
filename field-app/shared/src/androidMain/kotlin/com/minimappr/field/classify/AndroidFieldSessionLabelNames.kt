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
fun loadFieldSessionLabelNameLookup(modelStore: FieldModelStore): FieldSessionLabelNameLookup {
    fun readyFile(memberId: String, fileName: String): File? = modelStore.resolvedFile(memberId, fileName)?.let { File(it.absolutePath) }
    val birdnetNames = readyFile(FieldModelMemberIds.BIRDNET, FieldModelCatalog.BIRDNET_LABELS_FILE_NAME)
        ?.let(::loadBirdnetV3NameLookup) ?: FieldSpeciesNameLookup.NONE
    val yamnetClassMap = readyFile(FieldModelMemberIds.YAMNET, FieldModelCatalog.YAMNET_CLASS_MAP_FILE_NAME)?.let { file ->
        readOrNull { file.bufferedReader().useLines { YamnetClassMap.parse(it) } }
    }
    val droneHeadLabels = readyFile(FieldModelMemberIds.DRONE_HEAD, FieldModelCatalog.DRONE_HEAD_METADATA_FILE_NAME)?.let { file ->
        readOrNull { readEmbeddingHeadLabels(file) }
    }
    return FieldSessionLabelNameLookup(birdnetNames, yamnetClassMap, droneHeadLabels)
}

private fun <T> readOrNull(read: () -> T): T? = try {
    read()
} catch (unreadable: IOException) {
    null
} catch (malformed: IllegalArgumentException) {
    null
} catch (malformed: org.json.JSONException) {
    null
}
