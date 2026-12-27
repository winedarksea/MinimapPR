package com.minimappr.field.android

import org.junit.Assert.assertEquals
import org.junit.Test
import org.w3c.dom.Element
import java.io.File
import java.util.Properties
import javax.xml.parsers.DocumentBuilderFactory

private const val ANDROID_NAMESPACE = "http://schemas.android.com/apk/res/android"
private const val DUMP_PERMISSION = "android.permission.DUMP"
private val componentTags = listOf("activity", "activity-alias", "service", "receiver", "provider")

/**
 * What other apps can reach, read from this variant's merged manifest, so
 * a library or a new component cannot open a way in unnoticed. DUMP is held
 * by `adb shell` only.
 */
class ExportedComponentsTest {
    private val application: Element by lazy {
        val testConfiguration = Properties().apply {
            val stream = checkNotNull(ExportedComponentsTest::class.java.classLoader.getResourceAsStream("com/android/tools/test_config.properties"))
            stream.use(::load)
        }
        val factory = DocumentBuilderFactory.newInstance().apply { isNamespaceAware = true }
        val manifest = factory.newDocumentBuilder().parse(File(testConfiguration.getProperty("android_merged_manifest")))
        manifest.getElementsByTagName("application").item(0) as Element
    }

    private fun components(): List<Element> = componentTags
        .flatMap { tag -> application.getElementsByTagName(tag).let { nodes -> (0 until nodes.length).map { nodes.item(it) as Element } } }

    /** Component name to the permission a caller needs ("" = none). */
    private fun exportedComponents(): Map<String, String> = components()
        .filter { it.getAttributeNS(ANDROID_NAMESPACE, "exported") == "true" }
        .associate { it.getAttributeNS(ANDROID_NAMESPACE, "name") to it.getAttributeNS(ANDROID_NAMESPACE, "permission") }

    @Test
    fun onlyTheLauncherScreenIsOpenToOtherApps() {
        val everyBuild = mapOf(
            "com.minimappr.field.android.FieldMainActivity" to "",
            "androidx.profileinstaller.ProfileInstallReceiver" to DUMP_PERMISSION,
        )
        val debugOnly = mapOf(
            "com.minimappr.field.android.debug.ScriptLaunchActivity" to DUMP_PERMISSION,
            "com.minimappr.field.android.debug.ChirpLabDebugReceiver" to DUMP_PERMISSION,
            "com.minimappr.field.android.debug.DebugAudioPlaybackReceiver" to DUMP_PERMISSION,
            // Compose UI test host (ui-test-manifest, debugImplementation).
            "androidx.activity.ComponentActivity" to "",
        )
        assertEquals(if (BuildConfig.DEBUG) everyBuild + debugOnly else everyBuild, exportedComponents())
    }

    /**
     * In one task with the launcher screen, Android gives a script's request to whichever is on top.
     * The empty affinity also keeps other apps' screens out of the script screen's task.
     */
    @Test
    fun theScriptScreenHasATaskOfItsOwn() {
        val scriptScreen = components().filter { it.getAttributeNS(ANDROID_NAMESPACE, "name").endsWith(".ScriptLaunchActivity") }
        assertEquals(if (BuildConfig.DEBUG) 1 else 0, scriptScreen.size)
        for (screen in scriptScreen) {
            // Merged manifests keep the names; compiled ones would have the value 2.
            assertEquals("singleTask", screen.getAttributeNS(ANDROID_NAMESPACE, "launchMode"))
            assertEquals(true, screen.hasAttributeNS(ANDROID_NAMESPACE, "taskAffinity"))
            assertEquals("", screen.getAttributeNS(ANDROID_NAMESPACE, "taskAffinity"))
        }
    }

    /** ONNX Runtime's only component starts its usage reports to Microsoft; inference needs none. */
    @Test
    fun onnxRuntimeCannotStartItsTelemetry() {
        assertEquals(emptyList<String>(), components().map { it.getAttributeNS(ANDROID_NAMESPACE, "name") }.filter { it.startsWith("ai.onnxruntime.") })
    }

    @Test
    fun aReleaseBuildIsNotDebuggable() {
        assertEquals(BuildConfig.DEBUG, application.getAttributeNS(ANDROID_NAMESPACE, "debuggable") == "true")
    }
}
