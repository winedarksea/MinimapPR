package com.minimappr.field.session

import com.minimappr.field.FieldSessionConfiguration
import com.minimappr.field.ffi.FieldSessionTransport as FfiFieldSessionTransport
import com.minimappr.field.ffi.defaultFieldMeshTuning
import com.minimappr.field.ffi.defaultFieldPhoneClassifierChainJson
import com.minimappr.field.session.entry.SessionEntryFailure
import com.minimappr.field.session.entry.SessionEntryPreparationStep
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.session.entry.SessionTransportKind
import com.minimappr.field.session.entry.toSessionEntryDumpsysLine
import com.minimappr.field.settings.DEFAULT_REPORTABLE_SOUND_CATEGORIES
import com.minimappr.field.transport.InProcessFakeRelayWorker
import com.minimappr.field.transport.KtorRelaySessionTransport
import com.minimappr.field.transport.RelaySessionEntryException
import com.minimappr.field.transport.RelaySessionHarness
import com.minimappr.field.transport.awaitCondition
import com.minimappr.field.transport.createJvmWebSocketHttpClient
import com.minimappr.field.transport.wrongSecretFor
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking

/**
 * Session entry over the relay through the same opener the Android runner
 * uses, against the in-process fake Worker: a wrong code fails before the
 * runner's audio step, and two real FieldSessionControllers join and run
 * sealed over the relay with the host's join code in SESSION_ENTRY.
 */
class RelaySessionEntryTest {
    private val relay = InProcessFakeRelayWorker().start()
    private val harness = RelaySessionHarness(relay.baseUrl)
    private val sessionConfiguration = FieldSessionConfiguration()
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val joinTimeoutMilliseconds = 30_000L
    private val unansweredJoinTimeoutMilliseconds = 3_000L

    @AfterTest
    fun tearDown() {
        harness.close()
        scope.cancel()
        relay.close()
    }

    private fun opener(steps: MutableList<SessionEntryPreparationStep> = mutableListOf()) = FieldSessionTransportOpener(
        sessionConfiguration, { createJvmWebSocketHttpClient(sessionConfiguration) }, scope,
        discoverLanHost = { error("relay sessions never use NSD") },
        onPreparationStep = { step, _ -> steps += step },
        relayConfiguration = RelaySessionHarness.TEST_RELAY_CONFIGURATION,
    )

    private fun relayLaunch(role: SessionLaunchRole, joinCode: String? = null, relayUrl: String? = relay.baseUrl.toString()) =
        SessionLaunchParameters(
            role = role, airTemperatureC = 20.0, runId = "relay-test", transport = SessionTransportKind.CLOUD_RELAY,
            relayUrl = relayUrl, typedJoinCode = joinCode,
        )

    @Test
    fun wrongCodeFailsTypedBeforeAudioAndCountsAtTheHost() = runBlocking<Unit> {
        val host = harness.openHost()
        val steps = mutableListOf<SessionEntryPreparationStep>()
        var audioStarted = false
        val failure = assertFailsWith<RelaySessionEntryException> {
            opener(steps).open(relayLaunch(SessionLaunchRole.JOIN, wrongSecretFor(harness.currentJoinCode())))
            audioStarted = true // the runner's next step after open()
        }
        assertFalse(audioStarted, "the code exchange must settle before audio")
        assertEquals(SessionEntryFailure.WrongJoinCode(remainingAttempts = null), failure.toSessionEntryFailure())
        assertEquals(listOf(SessionEntryPreparationStep.RESOLVING_JOIN_CODE, SessionEntryPreparationStep.EXCHANGING_JOIN_CODE_KEYS), steps)
        awaitCondition("host counts the failed attempt") { host.joinCodes.display.value?.failedAttempts == 1 }
    }

    @Test
    fun missingRelayUrlOrCodeFailsWithoutTouchingTheNetwork() = runBlocking<Unit> {
        val notConfigured = assertFailsWith<SessionEntryFailedException> { opener().open(relayLaunch(SessionLaunchRole.HOST, relayUrl = null)) }
        assertEquals(SessionEntryFailure.RelayNotConfigured, notConfigured.toSessionEntryFailure())
        val noCode = assertFailsWith<SessionEntryFailedException> { opener().open(relayLaunch(SessionLaunchRole.JOIN, joinCode = null)) }
        assertEquals(SessionEntryFailure.JoinCodeMalformed, noCode.toSessionEntryFailure())
        val badUrl = assertFailsWith<SessionEntryFailedException> { opener().open(relayLaunch(SessionLaunchRole.HOST, relayUrl = "relay.local")) }
        assertIs<SessionEntryFailure.Unexpected>(badUrl.failure)
    }

    /** What the web page does: it takes the code and gives the key, and then cannot read a word of what this phone says. */
    @Test
    fun aHostThatTakesTheCodeButNeverAdmitsThisPhoneEndsTheJoin() = runBlocking<Unit> {
        harness.openHost()
        val opened = opener().open(relayLaunch(SessionLaunchRole.JOIN, harness.currentJoinCode()))
        val controller = FieldSessionController(
            opened.identity.deviceSetup("synthetic", "test", rollingBufferSeconds = 20, reportableSoundCategories = DEFAULT_REPORTABLE_SOUND_CATEGORIES).copy(transport = FfiFieldSessionTransport.CLOUD_RELAY),
            defaultFieldMeshTuning(), sessionConfiguration, opened.transport, playback = null, monotonicNanoTime = System::nanoTime,
        )
        controller.start(scope)
        try {
            val failure = assertFailsWith<SessionEntryFailedException> { requireAdmissionByRelayHost(controller.status, unansweredJoinTimeoutMilliseconds) }
            assertEquals(SessionEntryFailure.RelayHostGaveNoAnswer, failure.failure)
            assertTrue("web page" in failure.failure.userFacingExplanation)
        } finally {
            controller.close()
        }
    }

    @Test
    fun hostAndJoinerControllersRunSealedOverTheRelay() = runBlocking<Unit> {
        val chainJson = defaultFieldPhoneClassifierChainJson()
        val hostOpened = opener().open(relayLaunch(SessionLaunchRole.HOST))
        val hosted = assertNotNull(hostOpened.relayHost)
        val hostController = FieldSessionController(
            hostOpened.identity.deviceSetup("synthetic", "test", rollingBufferSeconds = 20, reportableSoundCategories = DEFAULT_REPORTABLE_SOUND_CATEGORIES).copy(transport = FfiFieldSessionTransport.CLOUD_RELAY),
            defaultFieldMeshTuning(), sessionConfiguration, hostOpened.transport, playback = null, monotonicNanoTime = System::nanoTime,
            sessionClassifierMembers = hostSessionClassifierMembers(chainJson),
        )
        hostController.start(scope)
        val code = assertNotNull(hosted.joinCodes.display.value).displayText
        val joinerOpened = opener().open(relayLaunch(SessionLaunchRole.JOIN, code))
        assertIs<KtorRelaySessionTransport>(joinerOpened.transport)
        val joinerController = FieldSessionController(
            joinerOpened.identity.deviceSetup("synthetic", "test", rollingBufferSeconds = 20, reportableSoundCategories = DEFAULT_REPORTABLE_SOUND_CATEGORIES).copy(transport = FfiFieldSessionTransport.CLOUD_RELAY),
            defaultFieldMeshTuning(), sessionConfiguration, joinerOpened.transport, playback = null, monotonicNanoTime = System::nanoTime,
        )
        joinerController.start(scope)
        try {
            requireAdmissionByRelayHost(joinerController.status, sessionConfiguration.relayHostAdmissionTimeoutMilliseconds)
            awaitCondition("joiner adopts the host's session settings", joinTimeoutMilliseconds) {
                joinerController.device.sessionSettings() != null
            }
            assertEquals(listOf<UShort>(3u), joinerController.device.sessionSettings()?.classifierMembers?.map { it.classifierModelId })
            assertFalse(hostController.device.syncStatus().transportUnsealed, "relay sessions are sealed")
            assertFalse(joinerController.device.syncStatus().transportUnsealed, "relay sessions are sealed")
            assertFalse(hostOpened.transport!!.advertisesLocally, "cloud sessions are never advertised")

            fun hostEntry() = runningSessionEntryState(
                SessionLaunchRole.HOST, SessionTransportKind.CLOUD_RELAY, hostController.status.value, emptyList(), relayHostEntryFacts(hosted),
            )
            awaitCondition("host picture lists both phones", joinTimeoutMilliseconds) {
                (hostEntry() as? SessionEntryState.HostingCellular)?.memberCount == 2
            }
            val line = hostEntry().toSessionEntryDumpsysLine()
            assertTrue(line.contains(""""join_code":"$code"""") && line.contains(""""member_count":2""") && line.contains(""""relay_connected":true"""), line)
            fun joinerEntry() = runningSessionEntryState(
                SessionLaunchRole.JOIN, SessionTransportKind.CLOUD_RELAY, joinerController.status.value, emptyList(), null,
            )
            // The status is refreshed on a timer, so it follows the device's own answer above.
            awaitCondition("joiner status says joined", joinTimeoutMilliseconds) { joinerEntry() is SessionEntryState.Joined }
        } finally {
            joinerController.close()
            hostController.close()
            hosted.close()
        }
    }
}
