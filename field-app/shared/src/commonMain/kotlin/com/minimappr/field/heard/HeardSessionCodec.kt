package com.minimappr.field.heard

private const val FORMAT_LINE = "heard-session 1"
private const val FIELD_SEPARATOR = "\t"
private const val HEADER_FIELD_COUNT = 3
private const val CALL_FIELD_COUNT = 4
private const val UNUSUAL = "unusual"

/** A [HeardSession] as lines of tab-separated text. */
object HeardSessionCodec {
    fun encode(session: HeardSession): String = buildString {
        appendLine(FORMAT_LINE)
        appendLine(listOf(session.startedAtUnixMs, session.endedAtUnixMs, session.leftOutCallCount).joinToString(FIELD_SEPARATOR))
        for (call in session.calls) {
            val unusual = if (call.unusualHere) UNUSUAL else ""
            appendLine(listOf(call.capturedAtUnixMs?.toString().orEmpty(), unusual, call.commonName.oneField(), call.whereText.oneField()).joinToString(FIELD_SEPARATOR))
        }
    }

    /** Throws [IllegalArgumentException] for anything [encode] did not write. */
    fun decode(text: String): HeardSession {
        val lines = text.lines().dropLastWhile { it.isEmpty() }
        require(lines.size >= 2 && lines.first() == FORMAT_LINE) { "not a heard-session file" }
        val header = lines[1].split(FIELD_SEPARATOR)
        require(header.size == HEADER_FIELD_COUNT) { "bad heard-session header" }
        return HeardSession(
            startedAtUnixMs = header[0].toLong(),
            endedAtUnixMs = header[1].toLong(),
            leftOutCallCount = header[2].toInt(),
            calls = lines.drop(2).map(::decodeCall),
        )
    }

    private fun decodeCall(line: String): HeardCall {
        val fields = line.split(FIELD_SEPARATOR)
        require(fields.size == CALL_FIELD_COUNT) { "bad heard-session call" }
        val (capturedAt, unusual, name, where) = fields
        return HeardCall(name, capturedAt.takeIf { it.isNotEmpty() }?.toLong(), where, unusual == UNUSUAL)
    }

    /** Phone names are typed by people and may hold anything. */
    private fun String.oneField() = replace(Regex("[\\t\\r\\n]+"), " ")
}
