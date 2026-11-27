package com.minimappr.field.classify

/**
 * `label_id` (V3 labels CSV row) → names, for the live screen, notification
 * and `SESSION_PICTURE`. Separate from the classifier so names resolve
 * without loading the 72 MB model, also for the partner phone's detections.
 */
fun interface FieldSpeciesNameLookup {
    fun labelFor(labelId: Int): BirdnetV3Label?

    companion object {
        /** No labels CSV on this phone: rows show the numeric label id. */
        val NONE = FieldSpeciesNameLookup { null }
    }
}

fun BirdnetV3LabelTable.asNameLookup(): FieldSpeciesNameLookup =
    FieldSpeciesNameLookup { labelId -> if (labelId in 0 until size) this[labelId] else null }

private const val UNKNOWN_LABEL_PREFIX = "label "

/** Common name, or `label <id>` when the CSV is missing or the id is out of range. */
fun FieldSpeciesNameLookup.commonNameOrId(labelId: UInt?): String {
    if (labelId == null) return "unknown"
    return labelFor(labelId.toInt())?.commonName ?: "$UNKNOWN_LABEL_PREFIX$labelId"
}
