package com.minimappr.field.heard

import java.io.File
import kotlin.io.path.createTempDirectory
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

class FileHeardSessionStoreTest {
    private val directory: File = createTempDirectory("heard-session").toFile()
    private val store = FileHeardSessionStore(File(directory, "heard-session.txt"))

    @AfterTest
    fun removeDirectory() {
        directory.deleteRecursively()
    }

    @Test
    fun savesReplacesAndLeavesNothingBehind() {
        assertNull(store.load())
        store.clear()
        store.save("first")
        store.save("second")
        assertEquals("second", store.load())
        store.clear()
        assertNull(store.load())
        assertEquals(emptyList(), directory.list().orEmpty().toList())
    }

    @Test
    fun clearAlsoRemovesWhatAKilledWriteLeft() {
        File(directory, "heard-session.txt.tmp").writeText("half a li")
        assertNull(store.load())
        store.clear()
        assertEquals(emptyList(), directory.list().orEmpty().toList())
    }
}
