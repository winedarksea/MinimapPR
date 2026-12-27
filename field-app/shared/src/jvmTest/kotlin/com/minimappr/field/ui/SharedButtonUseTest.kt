package com.minimappr.field.ui

import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** A button's look follows from its role, so no screen may bring a Material button of its own. */
class SharedButtonUseTest {
    private val uiSources = File("src/commonMain/kotlin/com/minimappr/field/ui")
    private val materialButton = Regex("""\b(TextButton|OutlinedButton|FilledTonalButton|ElevatedButton|IconButton|(?<![A-Za-z])Button)\s*[({]""")
    private val typedArrow = Regex("""["'][^"'\n]*[←‹][^"'\n]*["']""")

    private fun filesMatching(pattern: Regex): List<String> =
        uiSources.walk().filter { it.extension == "kt" && pattern.containsMatchIn(it.readText()) }.map { it.name }.sorted().toList()

    @Test
    fun onlyTheSharedComponentsDrawButtons() {
        assertTrue(uiSources.isDirectory, "${uiSources.absolutePath} is not the UI source")
        assertEquals(listOf("FieldButton.kt", "FieldIconButton.kt"), filesMatching(materialButton))
    }

    @Test
    fun noBackIsTypedAsText() = assertEquals(emptyList(), filesMatching(typedArrow))
}
