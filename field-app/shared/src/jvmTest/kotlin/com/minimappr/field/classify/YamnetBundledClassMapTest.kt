package com.minimappr.field.classify

import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals

/** The class map bundled with the YAMNet export parses to one row per score column. */
class YamnetBundledClassMapTest {
    // Gradle runs JVM tests from the shared module directory.
    private val bundledClassMap = File("../androidApp/src/main/assets/models/yamnet/yamnet_class_map.csv")

    @Test
    fun bundledClassMapHasEveryYamnetClassInScoreOrder() {
        val classMap = bundledClassMap.bufferedReader().useLines { YamnetClassMap.parse(it) }
        assertEquals(YAMNET_CLASS_COUNT, classMap.size)
        assertEquals(YamnetClass("/m/09x0r", "Speech"), classMap[0])
        assertEquals("Crow", classMap[CROW_ROW].displayName)
    }

    private companion object {
        const val YAMNET_CLASS_COUNT = 521
        const val CROW_ROW = 112
    }
}
