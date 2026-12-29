package com.minimappr.field

import com.minimappr.field.heard.HeardSessionConfiguration

/**
 * Operational constants for the shell, in one place (AGENTS.md: no magic
 * numbers). Mesh/DSP tunables live in minimappr-core (reached through
 * `FieldMeshTuning`), not here.
 */
data class FieldCaptureConfiguration(
    /** Device clock rate every TDOA computation in minimappr-core assumes. */
    val captureSampleRateHz: Int = 48_000,
    /** 20 ms blocks: one Stage-1 hop per read. */
    val captureBlockSampleCount: Int = 960,
    /**
     * OS capture buffer, in blocks. Large enough to ride out a GC pause on the
     * capture thread without an overrun (which would be a TDOA gap).
     */
    val audioRecordBufferBlockCount: Int = 16,
    /**
     * How long stopping capture waits for the read thread to exit before
     * releasing the recorder anyway. AudioRecord.stop() unblocks a blocking
     * read, so this is normally one 20 ms block; the bound keeps a wedged
     * audio HAL from hanging the main thread into an ANR.
     */
    val captureStopJoinTimeoutMilliseconds: Long = 500,
    /** AudioRecord.getTimestamp cadence: anchors for the device and the run log. */
    val captureTimestampIntervalMilliseconds: Long = 1_000,
    /** Duplex start waits this long for the first valid capture timestamp. */
    val firstCaptureTimestampTimeoutMilliseconds: Long = 3_000,
    /**
     * Capture timestamps advancing this much further than their frames is a
     * silent drop (`SilentCaptureDropDetector`). Above the Pixel 10 Pro XL's
     * 5.33 ms (one HAL burst) timestamp wander; matches the analyser's
     * `capture_timestamp_step_threshold_s` and the core anchor's jump gate.
     */
    val silentCaptureDropThresholdMilliseconds: Long = 15,
    /**
     * Capture timestamps closer than this to the detector's reference are
     * skipped: duplex start samples twice back to back (first valid, then the
     * sampler's immediate poll), where a few ms of jitter is a large step.
     * Half the 1 s sampling interval.
     */
    val silentCaptureDropMinimumAnchorSpacingMilliseconds: Long = 500,
    /**
     * `active_microphones` is logged on every AudioRecordingCallback and at
     * least this often, so a mic or effect switch the callback misses still
     * shows up within one period.
     */
    val activeMicrophonesLogIntervalMilliseconds: Long = 10_000,
)

data class FieldPlaybackConfiguration(
    val playbackSampleRateHz: Int = 48_000,
    /** 5 ms of stereo frames per AudioTrack write: splice granularity only. */
    val writeBlockFrameCount: Int = 240,
    /** AudioTrack buffer as a multiple of getMinBufferSize (underrun headroom). */
    val audioTrackBufferMinimumSizeMultiplier: Int = 2,
    /**
     * Floor on the AudioTrack buffer. Latency is irrelevant here (chirps are
     * scheduled through timestamps with a lead), underruns are not: a 5 ms
     * writer at a few-ms buffer would underrun on any scheduler hiccup.
     */
    val audioTrackMinimumBufferMilliseconds: Int = 40,
    /**
     * Frames beyond the last written frame a splice must start at. The writer
     * may be mid-block when a chirp is scheduled; one block plus slack.
     */
    val schedulingSafetyMarginMilliseconds: Long = 20,
    /** AudioTrack.getTimestamp refresh: keeps the scheduler anchor fresh. */
    val playbackTimestampPollIntervalMilliseconds: Long = 250,
    /** One playback anchor in this many polls goes to events.jsonl (~1 Hz). */
    val playbackTimestampLogEveryNthPoll: Int = 4,
    /** Duplex start waits this long for the first valid AudioTrack timestamp. */
    val firstPlaybackTimestampTimeoutMilliseconds: Long = 3_000,
    val writerThreadJoinTimeoutMilliseconds: Long = 1_000,
)

data class FieldNodeConfiguration(
    /** Plan: about 30 s of PCM kept for clip requests. */
    val rollingBufferSeconds: Int = 30,
)

/** Defaults for a chirp lab run when the launch intent omits an extra. */
data class FieldChirpLabConfiguration(
    /** Satellite fix interval logged into run recordings. */
    val gnssRecordingIntervalMilliseconds: Long = 1_000,
    val defaultPeriodMilliseconds: Int = 4_000,
    val defaultLeadMilliseconds: Int = 300,
    /** Matches the core scheduler's `chirp_band_hz` (12–18 kHz since 2026-11-26). */
    val defaultBandLowHz: Double = 12_000.0,
    val defaultBandHighHz: Double = 18_000.0,
    val defaultChirpDurationSeconds: Double = 0.05,
    val defaultLevelDbfs: Double = -6.0,
    /** Self-chirp search window either side of the predicted capture frame. */
    val selfChirpSearchMarginMilliseconds: Int = 150,
    /** Capture history kept for self-chirp windows; must exceed lead + margin. */
    val selfChirpCaptureRingSeconds: Int = 3,
    /** WAV writer queue in capture blocks (~10 s at 20 ms) before overflow. */
    val wavWriterQueueCapacityBlocks: Int = 512,
    /** Patch the WAV header this often so a killed run still has a near-true size. */
    val wavHeaderRefreshIntervalBlocks: Int = 250,
    val eventsWriterQueueCapacity: Int = 4_096,
    val attitudeSampleIntervalMilliseconds: Long = 1_000,
    /** Linear-acceleration frames kept for the mesh motion state and clip sensor frames (the simulator's 0.25 s). */
    val motionFrameIntervalMilliseconds: Long = 250,
    /** A frame up to this much early still counts as due (sensor delivery jitters around the requested period). */
    val motionFrameEarlyToleranceMilliseconds: Long = 25,
    /**
     * Motion frames and step events go to the session device in one batch this often, empty or not
     * (liveness). Clips cut inside the newest batch hold its last frame (core `device_motion`).
     */
    val motionReportIntervalMilliseconds: Long = 500,
    val thermalPollIntervalMilliseconds: Long = 10_000,
    /** Instrumented loopback acceptance: weakest-part self SNR. */
    val minimumAcceptableSelfSnrDb: Double = 15.0,
    /** A self chirp at or above this peak fraction counts as clipped. */
    val clippingPeakFraction: Float = 0.98f,
)

/** LAN session shell constants (transport, discovery, cadence). */
data class FieldSessionConfiguration(
    /** Device tick cadence: emission scheduling and round reporting latency. */
    val deviceTickIntervalMilliseconds: Long = 20,
    /** UI / dumpsys refresh of FieldSyncStatus. */
    val statusRefreshIntervalMilliseconds: Long = 250,
    /** `session_picture()` poll cadence (live screen, notification). dumpsys builds its own fresh picture. */
    val sessionPictureRefreshIntervalMilliseconds: Long = 1_000,
    val nsdServiceType: String = "_minimappr-field._tcp",
    val nsdTxtProtocolVersion: String = "1",
    /** Fixed so a typed IP:port join is easy; 0 would pick an ephemeral port. */
    val hostListenPort: Int = 47_480,
    val webSocketPath: String = "/minimappr-field",
    val webSocketPingIntervalMilliseconds: Long = 5_000,
    /** Generous: Wi-Fi power save stalls links for hundreds of ms. */
    val webSocketTimeoutMilliseconds: Long = 15_000,
    val joinerReconnectDelayMilliseconds: Long = 1_000,
    /** Per-connection outbound queue; full = drop and count (never block the tick). */
    val outboundQueueCapacityEnvelopes: Int = 256,
    val defaultAirTemperatureC: Double = 20.0,
    /** A join with no typed address waits this long for an NSD host. */
    val nsdAutoJoinTimeoutMilliseconds: Long = 30_000,
    /**
     * A Wi-Fi join fails when nothing at the host's address has answered for
     * this long. Several connection attempts fit in it, also over a Wi-Fi
     * that is slow to wake up. Once a host has answered it no longer applies.
     */
    val lanHostFirstAnswerTimeoutMilliseconds: Long = 25_000,
    /**
     * A join by code fails when the host accepted the code but has not taken
     * this phone into the session for this long. A phone does so in a few
     * seconds. The web page cannot: it takes the code and speaks another
     * message format.
     */
    val relayHostAdmissionTimeoutMilliseconds: Long = 25_000,
)

/**
 * On-phone BirdNET+ V3 classifier (FP16 pruned ONNX, same files as the PWA).
 * The model is pushed by `field-app/scripts/push_birdnet_model.sh` into
 * `getExternalFilesDir(modelDirectoryName)`, never bundled in the APK.
 */
data class FieldClassifierConfiguration(
    /** A ranked species at or above this score is reported as a detection. */
    val reportScoreThreshold: Float = 0.25f,
    /** Must match push_birdnet_model.sh and scripts/fetch_birdnet_v3.py. */
    val modelFileName: String = "BirdNET+_V3.0_Global_12K_FP16_pruned.onnx",
    val labelsFileName: String = "BirdNET+_V3.0_Global_12K_Labels.csv",
    /** `Context.getExternalFilesDir` type argument: `/sdcard/Android/data/<app>/files/models/`. */
    val modelDirectoryName: String = "models",
    /** BirdNET V3 input rate. */
    val inputSampleRateHz: Int = 32_000,
    /** One 3 s window: the PWA scheduler's length, and short enough not to dilute short calls. */
    val windowSampleCount: Int = 96_000,
    /** Classes kept per window (status, events.jsonl, reports); the threshold then picks detections. */
    val rankedSpeciesCount: Int = 5,
    /**
     * ONNX Runtime intra-op threads. Leaves cores for capture, the Rust tick
     * and transport; the A03s (mt6765) has 8 little cores.
     */
    val intraOpThreadCount: Int = 4,
    /**
     * Stop waits this long for an in-flight inference before returning. The
     * worker thread itself releases the model when it exits, so a slow phone
     * never has its session freed under a running inference.
     */
    val workerStopJoinTimeoutMilliseconds: Long = 3_000,
    /**
     * Host rescore requests (per-source species) waiting for the classifier
     * thread. They bypass the one-window gate (a source's answer must not be
     * dropped behind a window); past this the phone answers Busy and the
     * host leaves that source unnamed.
     */
    val rescoreQueueCapacity: Int = 2,
)

/**
 * Live screen, notification and session-picture polling. Display choices for
 * the skeleton UI; none of these feed the mesh.
 */
data class FieldLiveViewConfiguration(
    /** Newest couple bearings drawn on the relative plot; older ones fade out (alpha by age rank). */
    val plotMaximumCoupleBearingCount: Int = 3,
    /**
     * A bearing whose σ exceeds this is drawn as a thin dashed ray with no
     * wedge and worded "direction unclear": a wide wedge reads as a
     * confident sector when it is mostly noise.
     */
    val largeBearingSigmaDegrees: Double = 35.0,
    /**
     * Worded "straight along the line" only when the off-line angle and its
     * uncertainty together stay at or below this.
     */
    val alongTheLineMaximumOffLineDegrees: Double = 10.0,
    /** What a sentence says about a place must hold over this many σ. */
    val wordingSigmaMultiple: Double = 2.0,
    /** Closer than this to straight out, two phones are "roughly as near", however sure the angle. */
    val asNearMinimumDegreesFromStraightOut: Double = 5.0,
    /** "Roughly as near" is not said when the uncertainty reaches farther than this from straight out. */
    val asNearMaximumDegreesFromStraightOut: Double = 20.0,
    /** The newest bearing's species label on the plot is cut to this many characters. */
    val plotNewestBearingLabelMaximumCharacters: Int = 18,
    /** The plot is square but at most this fraction of the window height, so species rows stay above the fold. */
    val plotMaximumHeightFractionOfWindow: Float = 0.38f,
    /** Rows shown in the muted "Other sounds" group (non-bird BirdNET classes). */
    val otherSoundsMaximumRowCount: Int = 4,
    /** Smallest plot half-width, in baselines, so a lone pair is not drawn edge to edge. */
    val plotMinimumHalfWidthBaselines: Double = 3.0,
    /** Smallest plot half-width in metres, for a not-yet-ranged or very short baseline. */
    val plotMinimumHalfWidthMeters: Double = 2.0,
    /** Largest plot half-width in metres; farther entities are clamped to the edge. */
    val plotMaximumHalfWidthMeters: Double = 500.0,
    /** Target scale-bar length as a fraction of the plot width (rounded to 1/2/5 x 10^k). */
    val scaleBarTargetFractionOfWidth: Double = 0.25,
    /** A couple bearing names a species row when its call's onset is at most this much older than the row's newest call. */
    val bearingToDetectionMatchWindowSeconds: Double = 30.0,
    val speciesListMaximumRowCount: Int = 12,
    /**
     * The notification's "just now" / "N min ago" is re-checked this often.
     * The coarsest bucket step is a minute, so 30 s keeps it at most half a
     * bucket stale while re-posting (silently) only when the wording changes.
     */
    val notificationAgeRefreshSeconds: Long = 30,
    /**
     * Drone / gunshot alerts: a new event (a newer call of the category)
     * sounds again only when this long has passed since that category last
     * sounded; sooner events update the notification silently. A minute
     * keeps a hovering drone from buzzing every window yet re-alerts for a
     * return within one.
     */
    val soundAlertMinimumAudibleIntervalSeconds: Long = 60,
)

/** Who this phone says it is to its partner. */
data class FieldIdentityConfiguration(
    /** User-set phone name cap: fits a plot label and a bearing line on a 360 dp screen. */
    val phoneNameMaximumCharacters: Int = 24,
)

data class FieldAppConfiguration(
    val capture: FieldCaptureConfiguration = FieldCaptureConfiguration(),
    val playback: FieldPlaybackConfiguration = FieldPlaybackConfiguration(),
    val node: FieldNodeConfiguration = FieldNodeConfiguration(),
    val chirpLab: FieldChirpLabConfiguration = FieldChirpLabConfiguration(),
    val session: FieldSessionConfiguration = FieldSessionConfiguration(),
    val classifier: FieldClassifierConfiguration = FieldClassifierConfiguration(),
    val liveView: FieldLiveViewConfiguration = FieldLiveViewConfiguration(),
    val identity: FieldIdentityConfiguration = FieldIdentityConfiguration(),
    val location: FieldLocationConfiguration = FieldLocationConfiguration(),
    val regional: FieldRegionalLikelihoodConfiguration = FieldRegionalLikelihoodConfiguration(),
    val heardSession: HeardSessionConfiguration = HeardSessionConfiguration(),
)
