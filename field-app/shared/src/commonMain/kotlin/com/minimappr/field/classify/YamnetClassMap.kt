package com.minimappr.field.classify

/** One `yamnet_class_map.csv` row: AudioSet id and display name. */
data class YamnetClass(val audioSetMid: String, val displayName: String)

/**
 * `yamnet_class_map.csv` (`index,mid,display_name`), indexed by score
 * column. Columns are found by header name and `index` must equal the row,
 * so a reordered or truncated file fails loudly instead of mislabelling.
 */
class YamnetClassMap private constructor(private val classes: List<YamnetClass>) {
    val size: Int get() = classes.size

    operator fun get(row: Int): YamnetClass = classes[row]

    companion object {
        private const val INDEX_COLUMN = "index"
        private const val MID_COLUMN = "mid"
        private const val DISPLAY_NAME_COLUMN = "display_name"

        fun parse(lines: Sequence<String>): YamnetClassMap {
            val iterator = lines.filter { it.isNotEmpty() }.iterator()
            require(iterator.hasNext()) { "YAMNet class map is empty" }
            val header = BirdnetV3LabelTable.splitCsvLine(iterator.next(), Int.MAX_VALUE)
            fun columnOf(name: String): Int = header.indexOf(name).also { require(it >= 0) { "YAMNet class map lacks column '$name'" } }
            val indexColumn = columnOf(INDEX_COLUMN)
            val midColumn = columnOf(MID_COLUMN)
            val displayNameColumn = columnOf(DISPLAY_NAME_COLUMN)
            val keepColumnCount = maxOf(indexColumn, midColumn, displayNameColumn) + 1
            val classes = ArrayList<YamnetClass>()
            for (line in iterator) {
                val fields = BirdnetV3LabelTable.splitCsvLine(line, keepColumnCount)
                require(fields.size >= keepColumnCount) { "YAMNet class map row ${classes.size} has ${fields.size} columns" }
                require(fields[indexColumn].toIntOrNull() == classes.size) { "YAMNet class map row ${classes.size} declares index=${fields[indexColumn]}" }
                classes += YamnetClass(audioSetMid = fields[midColumn], displayName = fields[displayNameColumn])
            }
            return YamnetClassMap(classes)
        }
    }
}
