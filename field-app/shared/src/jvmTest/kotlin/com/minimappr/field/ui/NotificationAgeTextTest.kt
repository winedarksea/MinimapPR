package com.minimappr.field.ui

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotEquals
import kotlin.test.assertTrue

/** The notification's coarse age buckets, and their wording on the summary. */
class NotificationAgeTextTest {
    private val secondNs = 1_000_000_000L

    @Test
    fun ageBucketsReadJustNowThenMinutesThenHours() {
        assertEquals("just now", notificationAgeText(0.0))
        assertEquals("just now", notificationAgeText(-2.0), "a picture clock slightly behind still reads just now")
        assertEquals("just now", notificationAgeText(59.9))
        assertEquals("1\u00A0min ago", notificationAgeText(60.0))
        assertEquals("1\u00A0min ago", notificationAgeText(119.0))
        assertEquals("2\u00A0min ago", notificationAgeText(120.0))
        assertEquals("59\u00A0min ago", notificationAgeText(3_599.0))
        assertEquals("1\u00A0h ago", notificationAgeText(3_600.0))
        assertEquals("3\u00A0h ago", notificationAgeText(3 * 3_600.0 + 1_799.0))
    }

    @Test
    fun summaryTextGainsTheAgeOrSaysTheTimeIsUnknown() {
        val summary = NotificationSpeciesSummary("American Robin 0.82", "nearer SM-A037F than this one, either side of the line", callId = 1u, newestCallSessionTimeNs = 100 * secondNs)
        assertEquals("nearer SM-A037F than this one, either side of the line · just now", summary.withAgeText(130 * secondNs).text)
        assertEquals("nearer SM-A037F than this one, either side of the line · 1\u00A0min ago", summary.withAgeText(175 * secondNs).text)
        assertEquals(summary.title, summary.withAgeText(175 * secondNs).title)
        assertEquals("nearer SM-A037F than this one, either side of the line · received, time unknown", summary.withAgeText(null).text)
        val untimed = summary.copy(newestCallSessionTimeNs = null)
        assertEquals("nearer SM-A037F than this one, either side of the line · received, time unknown", untimed.withAgeText(175 * secondNs).text)
    }

    @Test
    fun theWordingChangesOnlyAtBucketEdgesSoTheTickerRepostsRarely() {
        val summary = NotificationSpeciesSummary("Robin", "heard by SM-A037F", callId = 1u, newestCallSessionTimeNs = 0L)
        val wordings = (0L..600L step 30L).map { seconds -> summary.withAgeText(seconds * secondNs).text }.distinct()
        assertEquals(11, wordings.size, "just now + 1..10 min over ten minutes of 30 s ticks: $wordings")
    }

    /** A clock refit moves the call time a little; the posted text must not re-post. */
    @Test
    fun aClockRefitThatKeepsTheWordingRendersTheSame() {
        val beforeRefit = NotificationSpeciesSummary("Robin 0.82", "heard by SM-A037F", callId = 1u, newestCallSessionTimeNs = 100 * secondNs)
        val afterRefit = beforeRefit.copy(newestCallSessionTimeNs = 100 * secondNs + 200_000_000L)
        val wordedBefore = beforeRefit.withAgeText(130 * secondNs)
        val wordedAfter = afterRefit.withAgeText(130 * secondNs)
        assertNotEquals(wordedBefore, wordedAfter, "the data classes differ by the call time")
        assertTrue(wordedBefore.rendersSameAs(wordedAfter))
        assertFalse(wordedBefore.rendersSameAs(beforeRefit.withAgeText(175 * secondNs)), "a new age bucket re-posts")
        assertFalse(wordedBefore.rendersSameAs(wordedBefore.copy(title = "Robin 0.91")), "a new score re-posts")
        assertFalse(wordedBefore.rendersSameAs(null), "back to the idle text re-posts")
    }
}
