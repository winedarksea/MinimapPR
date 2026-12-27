package com.minimappr.field.session

import com.minimappr.field.FieldClassifierConfiguration
import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.FieldSessionConfiguration
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.classify.ScoredSpecies
import com.minimappr.field.ffi.FieldPictureCoupleBearing
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.ffi.FieldSyncStatus
import com.minimappr.field.ffi.defaultFieldMeshTuning
import com.minimappr.field.settings.DEFAULT_REPORTABLE_SOUND_CATEGORIES
import com.minimappr.field.transport.KtorHostWebSocketServer
import com.minimappr.field.transport.KtorJoinerWebSocketClient
import com.minimappr.field.transport.createJvmWebSocketHttpClient
import com.minimappr.field.ui.live.speciesRows
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.cos
import kotlin.math.sin
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking

/** A classifying phone declares its model (BirdNET), as the app does; no runnable model means off duty. */
private val DECLARED_BIRDNET_MODEL_IDS = listOf<UShort>(3u)

/**
 * Two FieldSessionControllers (host + joiner) over a REAL Ktor WebSocket on
 * 127.0.0.1, with synthetic audio rendered from the chirps each device asks
 * to play. Runs in real time (~45–70 s): join, session-clock lock, at least
 * two completed chirp rounds with a range to the joiner, then three bird
 * calls at a known angle classified by a truth-graded fake BirdNET on both
 * phones' duty rota, ending in a couple bearing in the JOINER's picture.
 */
class KtorLoopbackSessionTest {
    private val loopbackAddress = "127.0.0.1"
    private val distanceM = 3.0
    /** The FFI's default d_ii for an unknown platform (`IslandSyncConfig`). */
    private val selfPathM = 0.02
    private val captureStepMilliseconds = 10L
    private val sessionTimeoutMilliseconds = 60_000L
    private val requiredRoundsCompleted = 2u
    private val rangeToleranceM = 0.05
    private val secondNs = 1_000_000_000L
    /** As the Rust couple test: 8 m from the midpoint, 45° off the A → B line. */
    private val callRangeFromMidpointM = 8.0
    private val callAngleFromPhone0ToPhone1Rad = PI / 4
    private val callStartTimesAfterRangingS = listOf(1L, 8L, 15L)
    private val bearingTimeoutAfterLastCallMilliseconds = 25_000L
    /**
     * Cone tolerance: 3σ or 0.05 rad (2.9°), whichever is larger (the Rust
     * test's bound). Kotlin renders chirps at the nearest sample, so sync
     * is a little coarser than there; at 3 m that is still well under 1°.
     */
    private val coneToleranceFloorRad = 0.05
    private val reconnectTimeoutMilliseconds = 20_000L
    /** Echoes after the reconnect; at the slow probe cadence (2 s) a few seconds' worth. */
    private val unicastsRequiredAfterReconnect = 2uL
    private val robin = ScoredSpecies(labelId = 11_173, commonName = "American Robin", scientificName = "Turdus migratorius", score = 0.82f)

    @Test
    fun hostAndJoinerAlignRangeAndAClassifiedCallReachesTheJoinerAsACoupleBearing() = runBlocking {
        val configuration = FieldSessionConfiguration(hostListenPort = 0)
        val tuning = defaultFieldMeshTuning().copy(periodicRoundIntervalMs = 3_000uL)
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val testStartNs = System.nanoTime()
        val trueNowNs = { System.nanoTime() - testStartNs }
        // Unrelated monotonic epochs: host booted ~3 h ago, joiner ~41 min.
        val phones = listOf(
            SyntheticPhone(monotonicOffsetNs = 10_800 * secondNs, captureStartTrueNs = 13_000_000),
            SyntheticPhone(monotonicOffsetNs = 2_460 * secondNs + 123_456_789, captureStartTrueNs = 370_000_000),
        )
        val world = SyntheticAcousticPairWorld(phones, distanceM, selfPathM, tuning.speedOfSound(), trueNowNs)
        val host = FieldSessionIdentity.newHost()
        val joiner = FieldSessionIdentity.newJoiner(expectedSessionId = null)
        val classifierConfiguration = FieldClassifierConfiguration()
        lateinit var hostController: FieldSessionController
        lateinit var joinerController: FieldSessionController
        val hostBridge = FieldSessionClassifierBridge(truthGradedFakeClassifier(robin), classifierConfiguration) { window, species ->
            hostController.reportClassification(window, species)
        }
        val joinerBridge = FieldSessionClassifierBridge(truthGradedFakeClassifier(robin), classifierConfiguration) { window, species ->
            joinerController.reportClassification(window, species)
        }
        val server = KtorHostWebSocketServer(host.nodeId, host.sessionId, configuration, bindAddress = loopbackAddress, requestedPort = 0)
        hostController = FieldSessionController(
            host.deviceSetup("synthetic", "test", rollingBufferSeconds = 20, reportableSoundCategories = DEFAULT_REPORTABLE_SOUND_CATEGORIES, canClassify = true).copy(availableClassifierModelIds = DECLARED_BIRDNET_MODEL_IDS), tuning, configuration, server,
            world.playbackPort(0), { phones[0].localNs(trueNowNs()) }, classificationSink = hostBridge,
        )
        phones[0].controller = hostController
        hostBridge.start()
        hostController.start(scope)
        val client = KtorJoinerWebSocketClient(loopbackAddress, server.boundPort, configuration, { createJvmWebSocketHttpClient(configuration) }, scope)
        joinerController = FieldSessionController(
            joiner.deviceSetup("synthetic", "test", rollingBufferSeconds = 20, reportableSoundCategories = DEFAULT_REPORTABLE_SOUND_CATEGORIES, canClassify = true).copy(availableClassifierModelIds = DECLARED_BIRDNET_MODEL_IDS), tuning, configuration, client,
            world.playbackPort(1), { phones[1].localNs(trueNowNs()) }, classificationSink = joinerBridge,
        )
        phones[1].controller = joinerController
        joinerBridge.start()
        joinerController.start(scope)
        scope.launch {
            while (isActive) {
                world.captureUpToNow()
                delay(captureStepMilliseconds)
            }
        }

        var hostStatus: FieldSyncStatus = hostController.device.syncStatus()
        var joinerStatus: FieldSyncStatus = joinerController.device.syncStatus()
        val deadline = System.currentTimeMillis() + sessionTimeoutMilliseconds
        while (System.currentTimeMillis() < deadline) {
            hostStatus = hostController.device.syncStatus()
            joinerStatus = joinerController.device.syncStatus()
            val ranged = hostStatus.peers.any { it.nodeId == joiner.nodeId && it.rangeM != null }
            if (joinerStatus.joined && ranged && hostStatus.roundsCompleted >= requiredRoundsCompleted) break
            delay(captureStepMilliseconds * 10)
        }
        try {
            assertTrue(joinerStatus.sessionClockAligned, "joiner never locked the session clock: $joinerStatus")
            assertTrue(joinerStatus.joined, "joiner never joined: $joinerStatus")
            assertEquals(host.sessionIdHex, joinerStatus.sessionIdHex, "typed-IP joiner adopts the host's session id")
            val trueOffsetMs = (phones[0].monotonicOffsetNs - phones[1].monotonicOffsetNs) / 1e6
            val measuredOffsetMs = assertNotNull(joinerStatus.sessionClockOffsetMs)
            assertTrue(abs(measuredOffsetMs - trueOffsetMs) < 5.0, "session offset $measuredOffsetMs ms vs $trueOffsetMs ms")
            assertTrue(hostStatus.roundsCompleted >= requiredRoundsCompleted, "only ${hostStatus.roundsCompleted} rounds: $hostStatus")
            assertTrue(hostStatus.mutedNodeIds.isEmpty(), "$hostStatus")
            val range = assertNotNull(hostStatus.peers.first { it.nodeId == joiner.nodeId }.rangeM)
            assertTrue(abs(range - distanceM) < rangeToleranceM, "range $range m vs $distanceM m: $hostStatus")
            assertTrue(hostStatus.toSnakeCaseJson().contains("\"rounds_completed\":${hostStatus.roundsCompleted}"))
            println("loopback session: rounds=${hostStatus.roundsCompleted} range=$range m offset=$measuredOffsetMs ms " +
                "rtt=${joinerStatus.sessionClockBestRoundTripMs} ms")

            val callEastM = distanceM / 2 + callRangeFromMidpointM * cos(callAngleFromPhone0ToPhone1Rad)
            val callNorthM = callRangeFromMidpointM * sin(callAngleFromPhone0ToPhone1Rad)
            val firstCallNs = trueNowNs()
            callStartTimesAfterRangingS.forEach { world.birdCalls += SyntheticBirdCall(firstCallNs + it * secondNs, callEastM, callNorthM) }
            val bearingDeadline = System.currentTimeMillis() + callStartTimesAfterRangingS.last() * 1_000 + bearingTimeoutAfterLastCallMilliseconds
            var joinerPicture: FieldSessionPicture? = null
            while (System.currentTimeMillis() < bearingDeadline) {
                joinerPicture = joinerController.sessionPictureNow()
                if (joinerPicture?.coupleBearings?.isNotEmpty() == true) break
                delay(captureStepMilliseconds * 50)
            }
            val picture = assertNotNull(joinerPicture)
            val diagnostics = "joiner picture: $picture\nhost classifier: ${hostBridge.status.value}\n" +
                "joiner classifier: ${joinerBridge.status.value}\nhost seam: ${hostController.status.value.classification}\n" +
                "joiner seam: ${joinerController.status.value.classification}"
            val bearing = assertNotNull(picture.coupleBearings.lastOrNull(), "no couple bearing reached the joiner: $diagnostics")
            assertCoupleBearing(bearing, host.nodeId, joiner.nodeId, world, callEastM, callNorthM, tuning.speedOfSound(), diagnostics)
            val detection = assertNotNull(picture.recentDetections.lastOrNull(), diagnostics)
            assertEquals(robin.labelId.toUInt(), detection.labelId, diagnostics)
            assertNotNull(detection.sessionTimeNs, "detection session time on the joiner: $diagnostics")
            assertTrue(picture.recentDetections.all { it.callId != null }, "the host puts every detection in a call: $diagnostics")
            // A detection's anchor only exists if the controller echoed the window's onset fields into
            // report_classification; without them the host silently falls back to window-centre matching.
            assertTrue(picture.recentDetections.any { it.anchorOnsetSessionTimeNs != null }, "no window onset reached the host: $diagnostics")
            val bearingCall = assertNotNull(picture.calls.firstOrNull { it.coupleBearingCallId == bearing.callId }, "no call links to the bearing: $diagnostics")
            assertEquals(robin.labelId.toUInt(), bearingCall.labelId, diagnostics)
            val robinRow = picture.speciesRows(FieldSpeciesNameLookup.NONE, FieldLiveViewConfiguration()).single { it.labelId == robin.labelId.toUInt() }
            assertEquals(picture.calls.count { it.labelId == robin.labelId.toUInt() }, robinRow.callCount, "species row counts calls: $diagnostics")
            assertTrue(robinRow.callCount <= callStartTimesAfterRangingS.size, "more calls than were played: $diagnostics")
            assertNotNull(robinRow.bearingText, "the row joins its call's bearing: $diagnostics")
            assertNotNull(picture.sessionTimeNs)
            val joinerStatus = joinerController.status.value
            val timedByThePicture = assertNotNull(joinerStatus.picture).callCaptureTimesNs()
            assertTrue(timedByThePicture.isNotEmpty(), "a played call has a capture time: $diagnostics")
            assertTrue(joinerStatus.callCaptureTimesNs.keys.containsAll(timedByThePicture.keys), "the controller publishes the calls' times: $diagnostics")
            val json = picture.toSessionPictureJson(joinerBridge.status.value, FieldSpeciesNameLookup.NONE)
            assertTrue(json.contains("\"couple_bearings\":[{") && json.contains("\"self_node_id\":${joiner.nodeId}"), json)
            assertTrue(json.contains("\"calls\":[{") && json.contains("\"bearing_call_id\":${bearing.callId}"), json)
            println("couple bearing on joiner: θ=${bearing.coneAngleRad} σ=${bearing.coneSigmaRad} nearer=${bearing.nearerNode} " +
                "classified host=${hostBridge.status.value.classifiedWindowCount} joiner=${joinerBridge.status.value.classifiedWindowCount}")
        } finally {
            hostBridge.stop()
            joinerBridge.stop()
            joinerController.close()
            hostController.close()
            scope.cancel()
        }
    }

    /**
     * Finding: a reconnected joiner never said Hello again, so the host's
     * server never rebound its new socket and dropped every unicast to it.
     * Clock echoes are unicasts: they must keep arriving after a reconnect.
     */
    @Test
    fun aJoinerThatReconnectsIsReboundAndKeepsReceivingUnicasts() = runBlocking {
        val configuration = FieldSessionConfiguration(hostListenPort = 0)
        val tuning = defaultFieldMeshTuning()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val testStartNs = System.nanoTime()
        val trueNowNs = { System.nanoTime() - testStartNs }
        // No audio: Hello, clock probes and echoes need none.
        val hostMonotonicOffsetNs = 5_000 * secondNs
        val joinerMonotonicOffsetNs = 900 * secondNs
        val host = FieldSessionIdentity.newHost()
        val joiner = FieldSessionIdentity.newJoiner(expectedSessionId = null)
        val server = KtorHostWebSocketServer(host.nodeId, host.sessionId, configuration, bindAddress = loopbackAddress, requestedPort = 0)
        val hostController = FieldSessionController(
            host.deviceSetup("synthetic", "test", rollingBufferSeconds = 20, reportableSoundCategories = DEFAULT_REPORTABLE_SOUND_CATEGORIES, canClassify = false), tuning, configuration, server,
            null, { trueNowNs() + hostMonotonicOffsetNs },
        )
        hostController.start(scope)
        val client = KtorJoinerWebSocketClient(loopbackAddress, server.boundPort, configuration, { createJvmWebSocketHttpClient(configuration) }, scope)
        val joinerController = FieldSessionController(
            joiner.deviceSetup("synthetic", "test", rollingBufferSeconds = 20, reportableSoundCategories = DEFAULT_REPORTABLE_SOUND_CATEGORIES, canClassify = false), tuning, configuration, client,
            null, { trueNowNs() + joinerMonotonicOffsetNs },
        )
        joinerController.start(scope)
        try {
            val exchangesBeforeDrop = awaitExchangesAbove(joinerController, 0u)
            val reconnectsBefore = client.counters().reconnectAttempts
            client.dropConnection()
            awaitTrue("joiner reconnects") { client.counters().reconnectAttempts > reconnectsBefore && client.counters().connectedPeerCount == 1 }
            val exchangesAfterReconnect = awaitExchangesAbove(joinerController, exchangesBeforeDrop + unicastsRequiredAfterReconnect)
            assertTrue(exchangesAfterReconnect > exchangesBeforeDrop, "clock echoes reach the reconnected joiner")
            assertEquals(1, server.counters().connectedPeerCount, "the new socket is bound to the joiner")
        } finally {
            joinerController.close()
            hostController.close()
            scope.cancel()
        }
    }

    private suspend fun awaitExchangesAbove(controller: FieldSessionController, floor: ULong): ULong {
        var accepted = controller.device.syncStatus().clockProbeExchangesAccepted
        awaitTrue("more than $floor clock exchanges (now $accepted)") {
            accepted = controller.device.syncStatus().clockProbeExchangesAccepted
            accepted > floor
        }
        return accepted
    }

    private suspend fun awaitTrue(description: String, condition: () -> Boolean) {
        val deadline = System.currentTimeMillis() + reconnectTimeoutMilliseconds
        while (System.currentTimeMillis() < deadline) {
            if (condition()) return
            delay(captureStepMilliseconds * 10)
        }
        throw AssertionError("timed out waiting for: $description")
    }

    /**
     * Truth in the core's convention: node A is the lower node id, θ is the
     * far-field-equivalent angle of the exact TDOA from the A → B axis,
     * cos θ = (r_A − r_B) / d, and the nearer node is the one with the shorter range.
     */
    @Suppress("LongParameterList")
    private fun assertCoupleBearing(
        bearing: FieldPictureCoupleBearing,
        hostNodeId: UInt,
        joinerNodeId: UInt,
        world: SyntheticAcousticPairWorld,
        callEastM: Double,
        callNorthM: Double,
        soundSpeedMps: Double,
        diagnostics: String,
    ) {
        val phoneOfNode = mapOf(hostNodeId to 0, joinerNodeId to 1)
        assertEquals(minOf(hostNodeId, joinerNodeId), bearing.nodeA, "node A is the lower id: $diagnostics")
        val call = SyntheticBirdCall(0, callEastM, callNorthM)
        val rangeA = call.rangeFrom(world.phoneEastM(phoneOfNode.getValue(bearing.nodeA)), 0.0)
        val rangeB = call.rangeFrom(world.phoneEastM(phoneOfNode.getValue(bearing.nodeB)), 0.0)
        val trueConeRad = acos(((rangeA - rangeB) / distanceM).coerceIn(-1.0, 1.0))
        val tolerance = maxOf(3 * bearing.coneSigmaRad, coneToleranceFloorRad)
        assertTrue(abs(bearing.coneAngleRad - trueConeRad) < tolerance, "θ ${bearing.coneAngleRad} vs truth $trueConeRad (tol $tolerance): $diagnostics")
        assertEquals(if (rangeA < rangeB) bearing.nodeA else bearing.nodeB, bearing.nearerNode, "nearer node: $diagnostics")
        val trueTdoaS = (rangeA - rangeB) / soundSpeedMps
        assertTrue(bearing.tdoaS * trueTdoaS > 0, "τ sign ${bearing.tdoaS} vs truth $trueTdoaS: $diagnostics")
        assertTrue(abs(bearing.baselineM - distanceM) < rangeToleranceM, "baseline ${bearing.baselineM}: $diagnostics")
        assertEquals(robin.labelId.toUInt(), bearing.labelId, diagnostics)
        assertTrue(bearing.hyperbolaPoints.isNotEmpty(), diagnostics)
    }
}

internal fun com.minimappr.field.ffi.FieldMeshTuning.speedOfSound(): Double =
    com.minimappr.field.ffi.speedOfSoundForTemperature(airTemperatureC)
