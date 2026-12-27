package com.minimappr.field.chirplab

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.media.AudioDeviceCallback
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import androidx.core.content.ContextCompat
import com.minimappr.field.FieldChirpLabConfiguration
import com.minimappr.field.ffi.FieldMotionSample
import com.minimappr.field.location.bootTimeToMonotonicNanoseconds
import com.minimappr.field.recording.FieldRunEventLog
import com.minimappr.field.recording.FieldRunEventTypes
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

private const val QUATERNION_COMPONENTS = 4
private const val LINEAR_ACCELERATION_COMPONENTS = 3
/** Rotation-vector `values[4]`: estimated heading accuracy, radians (−1 if unavailable). */
private const val HEADING_ACCURACY_VALUE_INDEX = 4
private const val MICROSECONDS_PER_MILLISECOND = 1_000
private const val NANOSECONDS_PER_MILLISECOND = 1_000_000L
/** getThermalHeadroom forecast horizon; 10 s matches the poll cadence. */
private const val THERMAL_FORECAST_SECONDS = 10

/**
 * Logs the run conditions the analyser needs to explain outliers:
 * attitude (rotation vector, 1 Hz; also forwarded to the session device
 * for the speaker–mic geometry correction), screen on/off, audio route
 * changes, thermal status/headroom (also forwarded) and media volume
 * changes. All callbacks only append to the non-blocking event log or hand
 * a small value to the session device; none touch the audio threads.
 *
 * Motion: linear acceleration (decimated to `motionFrameIntervalMilliseconds`)
 * and step-detector events, batched to the session device, which classifies
 * Still / Walking / Handling and attaches the frames to clips. Sensor
 * timestamps are boot time; they are mapped to MONOTONIC, the capture
 * anchor's clock.
 *
 * Attitude convention: `SensorManager.getQuaternionFromVector` gives the
 * unit quaternion (w, x, y, z) rotating the device frame (x right, y up the
 * screen, z out of the screen) into east-north-up, with north = magnetic
 * north (no declination applied). Heading accuracy is the sensor's own
 * estimate (`values[4]`), null when the sensor does not report one.
 */
class AndroidDeviceConditionMonitor(
    private val context: Context,
    private val configuration: FieldChirpLabConfiguration,
    private val eventLog: FieldRunEventLog,
    private val routedInputDescription: () -> String?,
    private val routedOutputDescription: () -> String?,
    private val onThermalHeadroom: (Float) -> Unit = {},
    private val onAttitude: (quaternionWxyz: List<Float>, headingAccuracyRadians: Float?) -> Unit = { _, _ -> },
    private val onMotion: (samples: List<FieldMotionSample>, stepMonotonicNanoseconds: List<Long>) -> Unit = { _, _ -> },
) {
    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val audioManager = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
    private val powerManager = context.getSystemService(Context.POWER_SERVICE) as PowerManager
    private val mainHandler = Handler(Looper.getMainLooper())
    private val jobs = mutableListOf<Job>()
    private val quaternion = FloatArray(QUATERNION_COMPONENTS)
    private var lastVolumeIndex: Int? = null
    private var lastAttitudeLoggedNs = Long.MIN_VALUE / 2
    @Volatile private var attitudeSensorName: String? = null
    // Motion state is touched only on the main handler (all sensor callbacks).
    private var latestOrientationWxyz: List<Float>? = null
    private val pendingMotionSamples = mutableListOf<FieldMotionSample>()
    private val pendingStepMonotonicNanoseconds = mutableListOf<Long>()
    private var lastMotionFrameBootNs = Long.MIN_VALUE / 2
    /** Flushes on a fixed cadence, also when empty: the device treats a silent shell as stale motion. */
    private val motionFlush = object : Runnable {
        override fun run() {
            onMotion(pendingMotionSamples.toList(), pendingStepMonotonicNanoseconds.toList())
            pendingMotionSamples.clear()
            pendingStepMonotonicNanoseconds.clear()
            mainHandler.postDelayed(this, configuration.motionReportIntervalMilliseconds)
        }
    }

    private val attitudeListener = object : SensorEventListener {
        override fun onSensorChanged(event: SensorEvent) {
            // The sampling period is only a hint (the Pixel delivers ~7 Hz): throttle here.
            if (event.timestamp - lastAttitudeLoggedNs < configuration.attitudeSampleIntervalMilliseconds * NANOSECONDS_PER_MILLISECOND) return
            lastAttitudeLoggedNs = event.timestamp
            SensorManager.getQuaternionFromVector(quaternion, event.values)
            val headingAccuracyRadians = event.values.getOrNull(HEADING_ACCURACY_VALUE_INDEX)?.takeIf { it.isFinite() && it >= 0f }
            eventLog.append(FieldRunEventTypes.ATTITUDE) {
                putNumbers("quaternion", quaternion.map { it.toDouble() })
                put("sensor", attitudeSensorName)
                put("heading_accuracy_rad", headingAccuracyRadians)
            }
            latestOrientationWxyz = quaternion.toList()
            onAttitude(quaternion.toList(), headingAccuracyRadians)
        }

        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
    }

    private val motionListener = object : SensorEventListener {
        override fun onSensorChanged(event: SensorEvent) {
            when (event.sensor.type) {
                Sensor.TYPE_STEP_DETECTOR -> pendingStepMonotonicNanoseconds += monotonicNanoseconds(event.timestamp)
                Sensor.TYPE_LINEAR_ACCELERATION -> {
                    // Events jitter around the requested period; a strict
                    // cut would skip every early one and halve the rate.
                    val minimumGapNs = (configuration.motionFrameIntervalMilliseconds - configuration.motionFrameEarlyToleranceMilliseconds) *
                        NANOSECONDS_PER_MILLISECOND
                    if (event.timestamp - lastMotionFrameBootNs < minimumGapNs) return
                    val acceleration = event.values.take(LINEAR_ACCELERATION_COMPONENTS)
                    if (!acceleration.all { it.isFinite() }) return
                    lastMotionFrameBootNs = event.timestamp
                    pendingMotionSamples += FieldMotionSample(monotonicNanoseconds(event.timestamp), acceleration, latestOrientationWxyz)
                }
            }
        }

        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
    }

    private fun monotonicNanoseconds(sensorBootTimeNs: Long): Long =
        bootTimeToMonotonicNanoseconds(sensorBootTimeNs, SystemClock.elapsedRealtimeNanos(), System.nanoTime())

    private val screenReceiver = object : BroadcastReceiver() {
        override fun onReceive(receiverContext: Context, intent: Intent) {
            eventLog.append(FieldRunEventTypes.SCREEN) { put("on", intent.action == Intent.ACTION_SCREEN_ON) }
        }
    }

    private val routeCallback = object : AudioDeviceCallback() {
        override fun onAudioDevicesAdded(addedDevices: Array<out AudioDeviceInfo>?) = logRoute()
        override fun onAudioDevicesRemoved(removedDevices: Array<out AudioDeviceInfo>?) = logRoute()
    }

    private val thermalListener = PowerManager.OnThermalStatusChangedListener { logThermal() }

    fun start(scope: CoroutineScope) {
        // Budget phones (the A03s) have no gyroscope, hence no ROTATION_VECTOR;
        // the accelerometer + magnetometer variant still gives the pose.
        val attitudeSensor = sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
            ?: sensorManager.getDefaultSensor(Sensor.TYPE_GEOMAGNETIC_ROTATION_VECTOR)
        attitudeSensorName = attitudeSensor?.stringType
        attitudeSensor?.let { sensor ->
            val periodMicroseconds = (configuration.attitudeSampleIntervalMilliseconds * MICROSECONDS_PER_MILLISECOND).toInt()
            sensorManager.registerListener(attitudeListener, sensor, periodMicroseconds, mainHandler)
        }
        // Either may be missing. No step detector (or ACTIVITY_RECOGNITION
        // denied): a walking phone reads as Handling. No linear
        // acceleration: steps alone decide Walking, else Still.
        sensorManager.getDefaultSensor(Sensor.TYPE_LINEAR_ACCELERATION)?.let { sensor ->
            val periodMicroseconds = (configuration.motionFrameIntervalMilliseconds * MICROSECONDS_PER_MILLISECOND).toInt()
            sensorManager.registerListener(motionListener, sensor, periodMicroseconds, mainHandler)
        }
        startStepDetector()
        mainHandler.postDelayed(motionFlush, configuration.motionReportIntervalMilliseconds)
        val screenFilter = IntentFilter().apply {
            addAction(Intent.ACTION_SCREEN_ON)
            addAction(Intent.ACTION_SCREEN_OFF)
        }
        ContextCompat.registerReceiver(context, screenReceiver, screenFilter, ContextCompat.RECEIVER_NOT_EXPORTED)
        eventLog.append(FieldRunEventTypes.SCREEN) { put("on", powerManager.isInteractive) }
        audioManager.registerAudioDeviceCallback(routeCallback, mainHandler)
        powerManager.addThermalStatusListener(context.mainExecutor, thermalListener)
        jobs += scope.launch(Dispatchers.Default) {
            while (isActive) {
                logThermal()
                delay(configuration.thermalPollIntervalMilliseconds)
            }
        }
        jobs += scope.launch(Dispatchers.Default) {
            while (isActive) {
                logVolumeIfChanged()
                delay(configuration.attitudeSampleIntervalMilliseconds)
            }
        }
    }

    /**
     * At start, and again once ACTIVITY_RECOGNITION is granted during a run.
     * Android may keep hiding the sensor until the process restarts; steps
     * then count from the next app start. Registering twice is refused by
     * the platform and harmless.
     */
    fun startStepDetector() {
        sensorManager.getDefaultSensor(Sensor.TYPE_STEP_DETECTOR)?.let { sensor ->
            sensorManager.registerListener(motionListener, sensor, SensorManager.SENSOR_DELAY_NORMAL, mainHandler)
        }
    }

    private fun logRoute() {
        eventLog.append(FieldRunEventTypes.ROUTE_CHANGE) {
            put("input", routedInputDescription())
            put("output", routedOutputDescription())
        }
    }

    private fun logThermal() {
        val headroom = powerManager.getThermalHeadroom(THERMAL_FORECAST_SECONDS).takeIf { it.isFinite() }
        eventLog.append(FieldRunEventTypes.THERMAL) {
            put("status", powerManager.currentThermalStatus)
            put("headroom", headroom)
        }
        headroom?.let(onThermalHeadroom)
    }

    private fun logVolumeIfChanged() {
        val index = audioManager.getStreamVolume(AudioManager.STREAM_MUSIC)
        if (index == lastVolumeIndex) return
        lastVolumeIndex = index
        eventLog.append(FieldRunEventTypes.VOLUME) {
            put("music_index", index)
            put("music_max", audioManager.getStreamMaxVolume(AudioManager.STREAM_MUSIC))
        }
    }

    fun stop() {
        jobs.forEach { it.cancel() }
        jobs.clear()
        sensorManager.unregisterListener(attitudeListener)
        sensorManager.unregisterListener(motionListener)
        mainHandler.removeCallbacks(motionFlush)
        runCatching { context.unregisterReceiver(screenReceiver) }
        audioManager.unregisterAudioDeviceCallback(routeCallback)
        powerManager.removeThermalStatusListener(thermalListener)
    }
}
