package com.minimappr.field.android

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.os.SystemClock
import androidx.lifecycle.Lifecycle
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.rule.GrantPermissionRule
import com.minimappr.field.android.debug.ScriptLaunchActivity
import com.minimappr.field.node.FieldCaptureServiceState
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatusBoard
import com.minimappr.field.permissions.FieldRuntimePermission
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Script launches and grants during a run, on the real activity and
 * service. The location test needs a fresh install (or `pm revoke` of both
 * location permissions first) and is skipped otherwise: revoking from here
 * would kill this process.
 */
@RunWith(AndroidJUnit4::class)
class FieldPermissionOnDeviceTest {
    private val waitTimeoutMilliseconds = 15_000L
    private val pollIntervalMilliseconds = 100L
    private val ignoredLaunchWatchMilliseconds = 3_000L
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val context = instrumentation.targetContext

    @get:Rule
    val recordAudioPermission: GrantPermissionRule = GrantPermissionRule.grant(Manifest.permission.RECORD_AUDIO)

    private fun await(what: String, condition: () -> Boolean) {
        val deadline = SystemClock.elapsedRealtime() + waitTimeoutMilliseconds
        while (SystemClock.elapsedRealtime() < deadline) {
            if (condition()) return
            SystemClock.sleep(pollIntervalMilliseconds)
        }
        throw AssertionError("timed out waiting for $what; status ${FieldServiceStatusBoard.status.value.serviceState}")
    }

    private fun capturedSamples() = FieldServiceStatusBoard.status.value.session?.capturedSampleCount ?: 0

    /** From the same app, so the system does not ask this test for DUMP. */
    private fun scriptStart() =
        Intent(context, ScriptLaunchActivity::class.java).putExtra(FieldLaunchExtras.MODE, FieldServiceMode.CAPTURE.wireName)

    private fun launchSoloAsAScriptDoes(): ActivityScenario<ScriptLaunchActivity> = ActivityScenario.launch(scriptStart())

    private fun awaitRunning() = await("the run") {
        FieldServiceStatusBoard.status.value.serviceState == FieldCaptureServiceState.RUNNING && capturedSamples() > 0
    }

    @After
    fun stopService() {
        FieldCaptureForegroundService.stop(context)
        await("the service to stop") { FieldCaptureForegroundService.activeInstance == null }
    }

    @Test
    fun aScriptLaunchRunsWithNoDialogInFront() {
        launchSoloAsAScriptDoes().use { scenario ->
            awaitRunning()
            // A permission dialog would have paused the activity.
            assertEquals(Lifecycle.State.RESUMED, scenario.state)
        }
    }

    /** What tapping the notification and its Stop send; works where notifications are not allowed. */
    @Test
    fun theNotificationOpensTheLauncherScreenAndStopsTheRun() {
        launchSoloAsAScriptDoes().use {
            awaitRunning()
            val notification = FieldCaptureNotification.build(context)
            val launcherScreen = instrumentation.addMonitor(FieldMainActivity::class.java.name, null, false)
            notification.contentIntent.send()
            val opened = checkNotNull(launcherScreen.waitForActivityWithTimeout(waitTimeoutMilliseconds)) { "the notification opened nothing" }
            assertEquals(FieldCaptureServiceState.RUNNING, FieldServiceStatusBoard.status.value.serviceState)

            notification.actions.single().actionIntent.send()
            await("the service to stop") { FieldCaptureForegroundService.activeInstance == null }
            instrumentation.runOnMainSync(opened::finish)
        }
    }

    /** Android would otherwise hand the request to the launcher screen on top, which ignores it. */
    @Test
    fun aScriptStartReachesTheScriptScreenBehindTheLauncherScreen() {
        launchSoloAsAScriptDoes().use {
            awaitRunning()
            stopService()
            val launcherScreen = instrumentation.addMonitor(FieldMainActivity::class.java.name, null, false)
            context.startActivity(Intent(context, FieldMainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
            val opened = checkNotNull(launcherScreen.waitForActivityWithTimeout(waitTimeoutMilliseconds)) { "the launcher screen did not open" }

            context.startActivity(scriptStart().addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
            await("the second run") { FieldCaptureForegroundService.activeInstance != null }
            awaitRunning()
            instrumentation.runOnMainSync(opened::finish)
        }
    }

    @Test
    fun theLauncherScreenIgnoresLaunchExtras() {
        val request = Intent(context, FieldMainActivity::class.java).putExtra(FieldLaunchExtras.MODE, FieldServiceMode.CAPTURE.wireName)
        ActivityScenario.launch<FieldMainActivity>(request).use { scenario ->
            assertEquals(Lifecycle.State.RESUMED, scenario.state)
            SystemClock.sleep(ignoredLaunchWatchMilliseconds)
            assertNull(FieldCaptureForegroundService.activeInstance)
        }
    }

    @Test
    fun locationGrantedDuringARunAddsTheServiceTypeAndKeepsTheRun() {
        val locationNames = FieldRuntimePermission.LOCATION.androidNames
        assumeTrue("location is already granted", locationNames.none { context.checkSelfPermission(it) == PackageManager.PERMISSION_GRANTED })
        launchSoloAsAScriptDoes().use { scenario ->
            awaitRunning()
            val service = checkNotNull(FieldCaptureForegroundService.activeInstance)
            assertEquals(ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE, service.foregroundServiceType)
            val samplesBefore = capturedSamples()

            locationNames.forEach { instrumentation.uiAutomation.grantRuntimePermission(context.packageName, it) }
            scenario.moveToState(Lifecycle.State.STARTED)
            scenario.moveToState(Lifecycle.State.RESUMED)

            await("the location type") { service.foregroundServiceType and ServiceInfo.FOREGROUND_SERVICE_TYPE_LOCATION != 0 }
            assertTrue(service.foregroundServiceType and ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE != 0)
            assertSame(service, FieldCaptureForegroundService.activeInstance)
            await("capture to go on") { capturedSamples() > samplesBefore }
            assertEquals(FieldCaptureServiceState.RUNNING, FieldServiceStatusBoard.status.value.serviceState)
        }
    }

    @Test
    fun approximateLocationAloneCountsAsAllowed() {
        val answers = fieldPermissionAnswers(
            mapOf(Manifest.permission.ACCESS_FINE_LOCATION to false, Manifest.permission.ACCESS_COARSE_LOCATION to true),
        )
        assertEquals(mapOf(FieldRuntimePermission.LOCATION to true), answers)
        assertTrue(fieldPermissionAnswers(emptyMap()).isEmpty())
    }
}
