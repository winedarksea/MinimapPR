package com.minimappr.field.classify

/**
 * Joins geomodel output columns to BirdNET audio label rows by `birdnet_id`
 * (docs/field_mode_progress/birdnet_v3.md: 10,926 of 11,725 audio classes
 * have an entry; matching by scientific name adds none).
 */
class BirdnetGeomodelLabelJoin private constructor(
    /** Geomodel output column per audio row; [NO_GEOMODEL_COLUMN] when none. */
    private val geomodelColumnByAudioRow: IntArray,
    val geomodelColumnCount: Int,
) {
    val audioRowCount: Int get() = geomodelColumnByAudioRow.size
    val joinedAudioRowCount: Int get() = geomodelColumnByAudioRow.count { it != NO_GEOMODEL_COLUMN }

    /** Model output (one row) → occurrence per audio row, NaN where the audio class has no entry. */
    fun occurrencesByAudioRow(geomodelScores: FloatArray): FloatArray {
        require(geomodelScores.size == geomodelColumnCount) { "geomodel returned ${geomodelScores.size} scores for $geomodelColumnCount labels" }
        return FloatArray(geomodelColumnByAudioRow.size) { row ->
            val column = geomodelColumnByAudioRow[row]
            if (column == NO_GEOMODEL_COLUMN) Float.NaN else geomodelScores[column]
        }
    }

    companion object {
        private const val NO_GEOMODEL_COLUMN = -1
        private const val LABELS_TXT_SEPARATOR = '\t'

        /** [geomodelLabelLines]: `Labels.txt` rows (`birdnet_id<TAB>scientific<TAB>common`), in output-column order. */
        fun build(geomodelLabelLines: Sequence<String>, audioLabels: BirdnetV3LabelTable): BirdnetGeomodelLabelJoin {
            val columnByBirdnetId = HashMap<String, Int>()
            var columnCount = 0
            for (line in geomodelLabelLines) {
                if (line.isEmpty()) continue
                val birdnetId = line.substringBefore(LABELS_TXT_SEPARATOR)
                require(columnByBirdnetId.put(birdnetId, columnCount) == null) { "geomodel labels repeat $birdnetId" }
                columnCount += 1
            }
            require(columnCount > 0) { "geomodel labels are empty" }
            val columns = IntArray(audioLabels.size) { row -> columnByBirdnetId[audioLabels[row].birdnetId] ?: NO_GEOMODEL_COLUMN }
            return BirdnetGeomodelLabelJoin(columns, columnCount)
        }
    }
}
