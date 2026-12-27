package com.minimappr.field.ui.heard

import com.minimappr.field.heard.HeardSession
import kotlin.time.ExperimentalTime
import kotlin.time.Instant

/** Dates and times in the phone's own zone and 12/24-hour style, which only the platform knows. */
interface FieldClockText {
    fun timeOfDay(unixMs: Long): String

    /** "Dec 26, 6:10 – 8:45 AM". */
    fun dateAndTimeRange(startUnixMs: Long, endUnixMs: Long): String
}

/** For shells and tests that have no zone; it says UTC so that nobody takes it for local time. */
@OptIn(ExperimentalTime::class)
object UtcClockText : FieldClockText {
    override fun timeOfDay(unixMs: Long) = "${Instant.fromEpochMilliseconds(unixMs).toString().substringAfter('T').take(HOURS_AND_MINUTES_LENGTH)} UTC"
    override fun dateAndTimeRange(startUnixMs: Long, endUnixMs: Long) =
        "${Instant.fromEpochMilliseconds(startUnixMs).toString().substringBefore('T')}, ${timeOfDay(startUnixMs)} – ${timeOfDay(endUnixMs)}"

    private const val HOURS_AND_MINUTES_LENGTH = 5
}

object HeardSessionUserFacingText {
    const val TITLE = "Heard this session"
    const val DONE = "Done"
    const val TIME_UNKNOWN = "time unknown"
    const val NOTHING_HEARD_TITLE = "No birds named"
    const val NOTHING_HEARD_MESSAGE = "No sound in this session was recognized as a bird."
    const val TEXT_ONLY = "This list is text only and goes away when you close it or listen again."

    fun callCount(session: HeardSession): String = when {
        session.leftOutCallCount > 0 ->
            "${session.calls.size} of ${session.calls.size + session.leftOutCallCount} calls are listed, the most this list holds. " +
                "Uncertain calls are left out first, then the oldest."
        session.calls.size == 1 -> "1 call"
        else -> "${session.calls.size} calls"
    }
}

object HeardSessionTestTags {
    const val SCREEN = "field-heard"
    const val SUMMARY = "field-heard-summary"
    const val LIST = "field-heard-list"
    const val EMPTY = "field-heard-empty"
    const val DONE = "field-heard-done"

    /** By place in the list, newest first. */
    fun call(index: Int): String = "field-heard-call-$index"
}
