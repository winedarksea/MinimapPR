package com.minimappr.field.android

import android.Manifest
import android.os.SystemClock
import com.minimappr.field.FieldAppConfiguration
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.rule.GrantPermissionRule
import com.minimappr.field.ffi.describeFrame
import com.minimappr.field.ffi.fieldFfiSurfaceVersion
import com.minimappr.field.node.FieldCaptureServiceState
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.node.FieldServiceStatusBoard
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Smoke test: app launches, the Rust library answers (FFI surface v5), the
 * CAPTURE-mode (Listen solo) foreground service starts, the solo device
 * advances and its session picture is polled.
 */
@RunWith(AndroidJUnit4::class)
class FieldAppSmokeTest {
    private val serviceStartTimeoutMilliseconds = 10_000L
    private val pollIntervalMilliseconds = 100L
    private val expectedFfiSurfaceVersion = 5u

    @get:Rule
    val recordAudioPermission: GrantPermissionRule = GrantPermissionRule.grant(Manifest.permission.RECORD_AUDIO)

    private fun awaitStatus(predicate: (FieldServiceStatus) -> Boolean): FieldServiceStatus {
        val deadline = SystemClock.elapsedRealtime() + serviceStartTimeoutMilliseconds
        while (SystemClock.elapsedRealtime() < deadline) {
            val status = FieldServiceStatusBoard.status.value
            if (predicate(status)) return status
            SystemClock.sleep(pollIntervalMilliseconds)
        }
        return FieldServiceStatusBoard.status.value
    }

    @Test
    fun appLaunchesServiceStartsAndFfiAnswers() {
        assertEquals(expectedFfiSurfaceVersion, fieldFfiSurfaceVersion())
        ActivityScenario.launch(FieldMainActivity::class.java).use { scenario ->
            scenario.onActivity { activity -> FieldCaptureForegroundService.start(activity, FieldLaunchRequest.Capture(defaultSoloLaunchParameters(FieldAppConfiguration())).toExtras()) }
            val running = awaitStatus {
                it.serviceState == FieldCaptureServiceState.RUNNING && (it.session?.capturedSampleCount ?: 0) > 0 && it.session?.picture != null
            }
            assertEquals(running.failureReason, FieldCaptureServiceState.RUNNING, running.serviceState)
            assertEquals(FieldServiceMode.CAPTURE, running.mode)
            assertTrue("capture advanced", (running.session?.capturedSampleCount ?: 0) > 0)
            assertTrue("solo session picture polled", running.session?.picture?.sessionTimeNs != null)

            FieldCaptureForegroundService.stop(InstrumentationRegistry.getInstrumentation().targetContext)
            val stopped = awaitStatus { it.serviceState == FieldCaptureServiceState.STOPPED }
            assertEquals(FieldCaptureServiceState.STOPPED, stopped.serviceState)
        }
        // A malformed frame must surface as the typed FFI error, not a crash.
        assertTrue(runCatching { describeFrame(byteArrayOf()) }.isFailure)
    }
}
