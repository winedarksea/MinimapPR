package com.minimappr.field.classify

/** One V3 label row: only the columns the field app uses. */
data class BirdnetV3Label(
    val birdnetId: String,
    val scientificName: String,
    val commonName: String,
    val taxonGroup: String,
)

/**
 * BirdNET+ V3 label CSV (`BirdNET+_V3.0_Global_12K_Labels.csv`), indexed by
 * data-row number = model output column. Same columns the PWA reads
 * (`field-birdnet-interop.js`: `common_name`, not `common_name_en`), found by
 * header name rather than position so a reordered CSV fails loudly instead of
 * mislabelling. The `ix` column must equal the row index, which is what makes
 * row index a valid `label_id`.
 */
class BirdnetV3LabelTable private constructor(private val labels: List<BirdnetV3Label>) {
    val size: Int get() = labels.size

    operator fun get(labelId: Int): BirdnetV3Label = labels[labelId]

    companion object {
        private const val INDEX_COLUMN = "ix"
        private const val BIRDNET_ID_COLUMN = "birdnet_id"
        private const val SCIENTIFIC_NAME_COLUMN = "scientific_name"
        private const val COMMON_NAME_COLUMN = "common_name"
        private const val TAXON_GROUP_COLUMN = "taxon_group"

        fun parse(lines: Sequence<String>): BirdnetV3LabelTable {
            val iterator = lines.filter { it.isNotEmpty() }.iterator()
            require(iterator.hasNext()) { "label CSV is empty" }
            val header = splitCsvLine(iterator.next(), Int.MAX_VALUE)
            fun columnOf(name: String): Int = header.indexOf(name).also { require(it >= 0) { "label CSV lacks column '$name'" } }
            val indexColumn = columnOf(INDEX_COLUMN)
            val birdnetIdColumn = columnOf(BIRDNET_ID_COLUMN)
            val scientificNameColumn = columnOf(SCIENTIFIC_NAME_COLUMN)
            val commonNameColumn = columnOf(COMMON_NAME_COLUMN)
            val taxonGroupColumn = columnOf(TAXON_GROUP_COLUMN)
            // The CSV carries ~40 translated-name columns; stop splitting after the last one used.
            val keepColumnCount = maxOf(indexColumn, birdnetIdColumn, scientificNameColumn, commonNameColumn, taxonGroupColumn) + 1
            val labels = ArrayList<BirdnetV3Label>()
            for (line in iterator) {
                val fields = splitCsvLine(line, keepColumnCount)
                require(fields.size >= keepColumnCount) { "label CSV row ${labels.size} has ${fields.size} columns" }
                val declaredIndex = fields[indexColumn].toIntOrNull()
                require(declaredIndex == labels.size) { "label CSV row ${labels.size} declares ix=${fields[indexColumn]}" }
                labels += BirdnetV3Label(
                    birdnetId = fields[birdnetIdColumn],
                    scientificName = fields[scientificNameColumn],
                    commonName = fields[commonNameColumn],
                    taxonGroup = fields[taxonGroupColumn],
                )
            }
            return BirdnetV3LabelTable(labels)
        }

        /** Quotes and doubled quotes, as in the PWA's splitter. */
        internal fun splitCsvLine(line: String, keepColumnCount: Int): List<String> {
            val fields = ArrayList<String>()
            val current = StringBuilder()
            var insideQuotes = false
            var position = 0
            while (position < line.length && fields.size < keepColumnCount) {
                val symbol = line[position]
                when {
                    insideQuotes && symbol == '"' && position + 1 < line.length && line[position + 1] == '"' -> {
                        current.append('"')
                        position += 1
                    }
                    insideQuotes && symbol == '"' -> insideQuotes = false
                    insideQuotes -> current.append(symbol)
                    symbol == '"' -> insideQuotes = true
                    symbol == ',' -> {
                        fields += current.toString()
                        current.clear()
                    }
                    else -> current.append(symbol)
                }
                position += 1
            }
            if (fields.size < keepColumnCount) fields += current.toString()
            return fields
        }
    }
}

/** Indices of the [count] largest scores, best first. O(n * count): count is single digits. */
fun rankHighestScores(scores: FloatArray, count: Int, admission: FieldSpeciesRowAdmission = FieldSpeciesRowAdmission.ALL): List<Int> {
    require(count > 0) { "count must be positive" }
    val ranked = ArrayList<Int>(count + 1)
    for (index in scores.indices) {
        val score = scores[index]
        if (ranked.size == count && score <= scores[ranked.last()]) continue
        if (!admission.admits(index, score)) continue
        var insertAt = ranked.size
        while (insertAt > 0 && scores[ranked[insertAt - 1]] < score) insertAt -= 1
        ranked.add(insertAt, index)
        if (ranked.size > count) ranked.removeAt(ranked.size - 1)
    }
    return ranked
}

fun BirdnetV3LabelTable.scoredSpecies(
    scores: FloatArray,
    count: Int,
    admission: FieldSpeciesRowAdmission = FieldSpeciesRowAdmission.ALL,
): FieldWindowSpeciesRanking {
    require(scores.size == size) { "model returned ${scores.size} scores for $size labels" }
    fun ranked(rows: FieldSpeciesRowAdmission) = rankHighestScores(scores, count, rows).map { labelId ->
        val label = this[labelId]
        ScoredSpecies(labelId, label.commonName, label.scientificName, scores[labelId])
    }
    return FieldWindowSpeciesRanking(admitted = ranked(admission), uncertain = ranked { row, score -> !admission.admits(row, score) })
}
