package com.minimappr.field.models

import java.io.File
import java.security.MessageDigest
import kotlin.test.Test
import kotlin.test.assertEquals

/** The app rejects a bundled model whose size or SHA-256 differs from its pin, so a retrained file needs new pins. */
class FieldBundledModelPinsTest {
    // Gradle runs JVM tests from the shared module directory.
    private val bundledModelsDirectory = File("../androidApp/src/main/assets/models")
    private val bundledManifests =
        listOf(FieldModelCatalog.yamnet, FieldModelCatalog.droneHead, FieldModelCatalog.birdnetGeomodel)

    @Test
    fun everyBundledModelFileMatchesItsPinnedSizeAndSha256() {
        val bundledFilesByName = bundledModelsDirectory.walkTopDown().filter { it.isFile }.associateBy { it.name }
        for (manifestFile in bundledManifests.flatMap { it.files }) {
            val bundledFile = bundledFilesByName.getValue(manifestFile.fileName)
            assertEquals(manifestFile.sizeBytes, bundledFile.length(), "size of ${manifestFile.fileName}")
            assertEquals(manifestFile.sha256Hex, sha256Hex(bundledFile), "SHA-256 of ${manifestFile.fileName}")
        }
    }

    private fun sha256Hex(file: File): String =
        MessageDigest.getInstance("SHA-256").digest(file.readBytes()).joinToString("") { "%02x".format(it) }
}
