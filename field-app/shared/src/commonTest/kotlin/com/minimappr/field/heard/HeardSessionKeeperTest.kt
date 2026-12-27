package com.minimappr.field.heard

import com.minimappr.field.classify.FieldRegionalMark
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull

internal val heardTwoCalls = HeardSession(
    startedAtUnixMs = 1_800_000_000_000L,
    endedAtUnixMs = 1_800_003_600_000L,
    calls = listOf(
        HeardCall("American Robin", 1_800_003_000_000L, "heard by this phone", FieldRegionalMark.NONE),
        HeardCall("House Wren", null, "nearer Pixel 3a than this one, either side of the line", FieldRegionalMark.UNUSUAL),
        HeardCall("House Wren", 1_800_001_000_000L, "heard by this phone", FieldRegionalMark.UNCERTAIN),
    ),
    leftOutCallCount = 7,
    countsOtherSoundsThanBirds = true,
)

class HeardSessionKeeperTest {
    private class FakeStore(var text: String? = null) : HeardSessionStore {
        var readFailure: Exception? = null
        override fun load() = readFailure?.let { throw it } ?: text
        override fun save(text: String) { this.text = text }
        override fun clear() { text = null }
    }

    private val store = FakeStore()
    private val failures = mutableListOf<String>()

    private fun keeperInANewProcess() = HeardSessionKeeper(store, failures::add)

    @Test
    fun theListIsThereWhenTheAppIsOpenedAfterTheProcessEnded() {
        keeperInANewProcess().run {
            onRunStarted()
            onRunEnded(heardTwoCalls)
        }
        val reopened = keeperInANewProcess().apply { restore() }
        assertEquals(heardTwoCalls, reopened.unread.value)
        reopened.dismiss()
        assertNull(reopened.unread.value)
        assertNull(store.text)
    }

    @Test
    fun aNewRunRemovesTheOldList() {
        val keeper = keeperInANewProcess().apply { onRunEnded(heardTwoCalls) }
        keeper.onRunStarted()
        assertNull(keeper.unread.value)
        assertNull(store.text)
    }

    @Test
    fun aRunThatStartsBeforeTheOldListIsReadWins() {
        store.text = HeardSessionCodec.encode(heardTwoCalls)
        val keeper = keeperInANewProcess().apply { onRunStarted() }
        store.text = HeardSessionCodec.encode(heardTwoCalls)
        keeper.restore()
        assertNull(keeper.unread.value)
    }

    @Test
    fun aBrokenFileIsReportedAndDeleted() {
        store.text = "something else"
        assertNull(keeperInANewProcess().apply { restore() }.unread.value)
        assertEquals(1, failures.size)
        assertNull(store.text)
    }

    @Test
    fun aFileFromAnOlderBuildIsDeletedToo() {
        store.text = HeardSessionCodec.encode(heardTwoCalls).replaceFirst("heard-session 2", "heard-session 1")
        assertNull(keeperInANewProcess().apply { restore() }.unread.value)
        assertEquals(1, failures.size)
        assertNull(store.text)
    }

    @Test
    fun aFileThatOnlyFailedToReadIsReportedAndKept() {
        store.text = HeardSessionCodec.encode(heardTwoCalls)
        store.readFailure = IllegalStateException("EIO")
        assertNull(keeperInANewProcess().apply { restore() }.unread.value)
        assertEquals(1, failures.size)
        store.readFailure = null
        assertEquals(heardTwoCalls, keeperInANewProcess().apply { restore() }.unread.value)
    }

    @Test
    fun aFileFromANewerBuildIsReportedAndKept() {
        val newer = "heard-session 3\nsomething this build does not know\n"
        store.text = newer
        assertNull(keeperInANewProcess().apply { restore() }.unread.value)
        assertEquals(1, failures.size)
        assertEquals(newer, store.text)
    }

    @Test
    fun textSurvivesTheFile() {
        assertEquals(heardTwoCalls, HeardSessionCodec.decode(HeardSessionCodec.encode(heardTwoCalls)))
        val empty = heardTwoCalls.copy(calls = emptyList(), leftOutCallCount = 0)
        assertEquals(empty, HeardSessionCodec.decode(HeardSessionCodec.encode(empty)))
        val oddName = empty.copy(calls = listOf(HeardCall("American Robin", 5L, "heard near my\tphone\n2", FieldRegionalMark.NONE)))
        assertEquals("heard near my phone 2", HeardSessionCodec.decode(HeardSessionCodec.encode(oddName)).calls.single().whereText)
        assertFailsWith<IllegalArgumentException> { HeardSessionCodec.decode(HeardSessionCodec.encode(heardTwoCalls) + "cut") }
    }
}
