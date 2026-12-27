package com.minimappr.field.heard

import com.minimappr.field.classify.FieldRegionalMark

private const val FORMAT_NAME = "heard-session "
private const val FORMAT_VERSION = 2
private const val FORMAT_LINE = "$FORMAT_NAME$FORMAT_VERSION"
private const val FIELD_SEPARATOR = "\t"
private const val HEADER_FIELD_COUNT = 4
private const val CALL_FIELD_COUNT = 4
private val MARK_WORDS = mapOf(FieldRegionalMark.NONE to "", FieldRegionalMark.UNUSUAL to "unusual", FieldRegionalMark.UNCERTAIN to "uncertain")

/** The text was written by a later build: nothing is wrong with it, only this build cannot read it. */
class NewerHeardSessionFormatException(formatLine: String) : Exception("written by a newer build: $formatLine")

/** A [HeardSession] as lines of tab-separated text. */
object HeardSessionCodec {
    fun encode(session: HeardSession): String = buildString {
        appendLine(FORMAT_LINE)
        appendLine(listOf(session.startedAtUnixMs, session.endedAtUnixMs, session.leftOutCallCount, session.countsOtherSoundsThanBirds).joinToString(FIELD_SEPARATOR))
        for (call in session.calls) {
            val mark = MARK_WORDS.getValue(call.regionalMark)
            appendLine(listOf(call.capturedAtUnixMs?.toString().orEmpty(), mark, call.commonName.oneField(), call.whereText.oneField()).joinToString(FIELD_SEPARATOR))
        }
    }

    /** Throws [NewerHeardSessionFormatException] for a later format, [IllegalArgumentException] for anything else [encode] did not write. */
    fun decode(text: String): HeardSession {
        val lines = text.lines().dropLastWhile { it.isEmpty() }
        val version = lines.firstOrNull()?.takeIf { it.startsWith(FORMAT_NAME) }?.removePrefix(FORMAT_NAME)?.toIntOrNull()
        if (version != null && version > FORMAT_VERSION) throw NewerHeardSessionFormatException(lines.first())
        require(lines.size >= 2 && lines.first() == FORMAT_LINE) { "not a heard-session file" }
        val header = lines[1].split(FIELD_SEPARATOR)
        require(header.size == HEADER_FIELD_COUNT) { "bad heard-session header" }
        return HeardSession(
            startedAtUnixMs = header[0].toLong(),
            endedAtUnixMs = header[1].toLong(),
            leftOutCallCount = header[2].toInt(),
            countsOtherSoundsThanBirds = header[3].toBooleanStrict(),
            calls = lines.drop(2).map(::decodeCall),
        )
    }

    private fun decodeCall(line: String): HeardCall {
        val fields = line.split(FIELD_SEPARATOR)
        require(fields.size == CALL_FIELD_COUNT) { "bad heard-session call" }
        val (capturedAt, markWord, name, where) = fields
        val mark = requireNotNull(MARK_WORDS.entries.firstOrNull { it.value == markWord }) { "bad heard-session mark" }.key
        return HeardCall(name, capturedAt.takeIf { it.isNotEmpty() }?.toLong(), where, mark)
    }

    /** Phone names are typed by people and may hold anything. */
    private fun String.oneField() = replace(Regex("[\\t\\r\\n]+"), " ")
}
