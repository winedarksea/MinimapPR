package com.minimappr.field.android

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Test
import java.io.File
import java.util.zip.ZipFile

/**
 * Which app classes read what an intent carries, from this variant's
 * compiled classes. [FieldMainActivity] is exported, so any app can send it
 * extras: it must never look at them. Runs for both build types.
 */
class LaunchRequestSourceTest {
    private val packagePath = "com/minimappr/field/android/"

    /** Names of the Intent/Activity accessors through which a sender's content comes in. */
    private val intentContentAccessor = Regex("get[A-Za-z]*Extras?|getIntent|getData|getDataString|getClipData|hasExtra")

    /** An inherited method may be compiled as a call on any class down to ours. */
    private val intentOwners = setOf(
        "android/content/Intent", "android/app/Activity", "androidx/activity/ComponentActivity",
        "${packagePath}FieldMainActivity", "${packagePath}debug/ScriptLaunchActivity",
    )

    /** File name to bytes, from the class directory or jar that holds the screen under test. */
    private val compiledAppClasses: Map<String, ByteArray> by lazy {
        val location = File(FieldMainActivity::class.java.protectionDomain.codeSource.location.toURI())
        if (location.isDirectory) {
            File(location, packagePath).walk().filter { it.extension == "class" }.associate { it.name to it.readBytes() }
        } else {
            ZipFile(location).use { jar ->
                jar.entries().asSequence().filter { it.name.startsWith(packagePath) && it.name.endsWith(".class") }
                    .associate { entry -> entry.name.substringAfterLast('/') to jar.getInputStream(entry).use { it.readBytes() } }
            }
        }
    }

    /** Outermost class name, so a lambda counts as the class it is written in. */
    private fun classesReadingIntentContent(): Set<String> = compiledAppClasses
        .filterValues { memberNamesReferencedBy(it, intentOwners).any(intentContentAccessor::matches) }
        .keys.map { it.removeSuffix(".class").substringBefore('$') }
        .toSet()

    @Test
    fun onlyTheServiceAndTheDebugEntriesReadIntents() {
        val service = setOf("FieldCaptureForegroundService")
        val debugEntries = setOf("ScriptLaunchActivity", "ChirpLabDebugReceiver", "DebugAudioPlaybackReceiver")
        assertEquals(if (BuildConfig.DEBUG) service + debugEntries else service, classesReadingIntentContent())
    }

    @Test
    fun theExportedScreenDoesNotHandleNewIntents() {
        val names = compiledAppClasses.filterKeys { it.startsWith("FieldMainActivity") }.values.flatMap(::utf8Constants)
        assertFalse(names.contains("onNewIntent"))
    }
}
