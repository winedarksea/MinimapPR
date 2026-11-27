package com.minimappr.field.classify

import java.io.File
import java.io.IOException

/**
 * Names for the live list and SESSION_PICTURE from the pushed labels CSV,
 * parsed without the model. Null when the file is absent or malformed:
 * rows then show `label <id>`, which is honest about what is missing.
 */
fun loadBirdnetV3NameLookup(labelsFile: File): FieldSpeciesNameLookup? {
    if (!labelsFile.isFile) return null
    return try {
        labelsFile.bufferedReader().useLines { BirdnetV3LabelTable.parse(it) }.asNameLookup()
    } catch (unreadable: IOException) {
        null
    } catch (malformed: IllegalArgumentException) {
        null
    }
}
