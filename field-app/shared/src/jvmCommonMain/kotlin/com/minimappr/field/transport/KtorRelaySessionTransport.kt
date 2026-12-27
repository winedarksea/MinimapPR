package com.minimappr.field.transport

import com.minimappr.field.ffi.FieldFfiException
import com.minimappr.field.ffi.FieldRelayLink
import com.minimappr.field.ffi.FieldRelayLinkEvent
import com.minimappr.field.ffi.FieldRelayLinkStatus
import com.minimappr.field.ffi.relayConnectPathAndQuery
import io.ktor.client.HttpClient
import io.ktor.client.plugins.websocket.DefaultClientWebSocketSession
import io.ktor.client.plugins.websocket.webSocket
import io.ktor.websocket.Frame
import io.ktor.websocket.readBytes
import io.ktor.websocket.readText
import kotlinx.atomicfu.atomic
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import kotlin.coroutines.cancellation.CancellationException
import kotlin.time.TimeSource

/**
 * The cloud relay as a session transport: one WebSocket to the relay
 * Worker, driven through the sans-IO `FieldRelayLink` (sealing, SPAKE2
 * join-code exchange, chunking, resume, backoff all live in Rust). This
 * class only moves frames and turns link events into listener calls and
 * [state] / [linkEvents].
 *
 * Shape: a [FieldSessionTransport] like the LAN transports, so
 * `FieldSessionController` drives either one. Envelopes reach the device
 * through [FieldSessionTransportListener] rather than a Flow: the controller
 * consumes them synchronously and a Flow would need a drop policy for
 * protocol traffic.
 *
 * Joiner order (plan: wrong code fails before audio): [connect], then
 * [awaitJoinerAdmission]; only then build/start the session controller,
 * whose [start] attaches the listener (and replays link-up if it is
 * already up). Hosts may call [start] directly.
 *
 * Threading: [send] is called from the device tick and never blocks (the
 * link queues; the writer coroutine drains). Every link call is cheap and
 * takes only the link's own mutex. Link events are handled one call at a
 * time under [linkEventLock], and the listener attaches under it too, so it
 * hears every change once and in order, before [state] shows it. The
 * listener may call [send]; nothing it waits for may take that lock.
 */
class KtorRelaySessionTransport(
    private val link: FieldRelayLink,
    private val baseUrl: RelayBaseUrl,
    private val relaySessionName: String,
    private val roleToken: String,
    private val httpClientFactory: () -> HttpClient,
    private val scope: CoroutineScope,
    private val configuration: RelayTransportConfiguration = RelayTransportConfiguration(),
    private val diagnosticLog: (String) -> Unit = {},
) : FieldSessionTransport {
    private val clockOrigin = TimeSource.Monotonic.markNow()
    private val isHost = link.status().isHost
    private val mutableState = MutableStateFlow(RelayTransportState(isHost = isHost))
    private val mutableLinkEvents = MutableSharedFlow<FieldRelayLinkEvent>(
        extraBufferCapacity = configuration.linkEventBufferCapacity,
        onBufferOverflow = BufferOverflow.DROP_OLDEST,
    )
    private val wakeTransmitter = Channel<Unit>(Channel.CONFLATED)
    private val envelopesRejectedByLink = atomic(0L)
    private val envelopesReceivedWithoutListener = atomic(0L)
    private val reconnectAttempts = atomic(0L)
    @Volatile private var listener: FieldSessionTransportListener? = null
    @Volatile private var closed = false
    private val linkEventLock = Any()
    private var connectionJob: Job? = null
    private var client: HttpClient? = null

    /** Socket, readiness, peers and admission, derived from link events. */
    val state: StateFlow<RelayTransportState> = mutableState.asStateFlow()

    /**
     * Every link event except `EnvelopeReceived` (those go to the listener),
     * for the host's join-code display and the entry UI.
     */
    val linkEvents: SharedFlow<FieldRelayLinkEvent> = mutableLinkEvents.asSharedFlow()

    override val endpointDescription: String get() = "relay $baseUrl session $relaySessionName"

    /** Cloud sessions are joined by code only, never advertised on the local network. */
    override val advertisesLocally: Boolean get() = false

    /** Opens the socket loop without a listener (joiner admission first). Idempotent. */
    @Synchronized
    fun connect() {
        check(!closed) { "relay transport is closed" }
        if (connectionJob != null) return
        val httpClient = httpClientFactory().also { it.throwTypedRelayConnectRefusals() }
        client = httpClient
        connectionJob = scope.launch(Dispatchers.IO) {
            while (isActive) {
                val refusal = connectOnce(httpClient)
                handleEventsOf {
                    if (refusal == null) {
                        link.onSocketClosed(nowMilliseconds())
                    } else {
                        link.onConnectRefused(refusal.httpStatusCode.toUShort(), refusal.responseBody, nowMilliseconds())
                    }
                }
                // A lifetime cap latches the link: it never reconnects, so neither does this loop
                // (each attempt would be a billed refused connect). The live-socket cap backs off below.
                if (link.status().relaySessionCapReached) {
                    diagnosticLog("relay session cap reached: not reconnecting")
                    break
                }
                while (isActive && !link.reconnectDue(nowMilliseconds())) {
                    delay(configuration.reconnectDuePollIntervalMilliseconds)
                }
                reconnectAttempts.incrementAndGet()
                mutableState.update { it.copy(reconnectAttempts = reconnectAttempts.value) }
            }
        }
    }

    override fun start(listener: FieldSessionTransportListener) {
        synchronized(linkEventLock) {
            this.listener = listener
            if (mutableState.value.linkReady) notifyLinkState(listener, true)
            if (mutableState.value.relaySessionCapReached) notifyRelaySessionCap(listener)
        }
        connect()
    }

    /**
     * Joiner: suspends until the host accepted the code and the link is
     * ready. Throws [RelaySessionEntryException] with
     * [RelaySessionEntryFailure.JoinCodeRejectedByHost] on a wrong code or
     * [RelaySessionEntryFailure.JoinCodeExchangeTimedOut].
     */
    suspend fun awaitJoinerAdmission() {
        check(!isHost) { "only a joiner is admitted by code" }
        val timeout = configuration.joinerAdmissionTimeoutMilliseconds
        val settled = withTimeoutOrNull(timeout) {
            state.first { it.joinerAdmission == RelayJoinerAdmission.REJECTED || (it.joinerAdmission == RelayJoinerAdmission.ACCEPTED && it.linkReady) }
        } ?: throw RelaySessionEntryException(RelaySessionEntryFailure.JoinCodeExchangeTimedOut(timeout))
        if (settled.joinerAdmission == RelayJoinerAdmission.REJECTED) {
            throw RelaySessionEntryException(RelaySessionEntryFailure.JoinCodeRejectedByHost)
        }
    }

    /** Joiner: a corrected code after a rejection, on the same socket (never automatic). */
    fun retryJoinCode(typedJoinCode: String) {
        handleEventsOf {
            link.joinerRetryJoinCode(typedJoinCode).also {
                mutableState.update { it.copy(joinerAdmission = RelayJoinerAdmission.AWAITING_HOST) }
            }
        }
        wakeTransmitter.trySend(Unit)
    }

    /** `FieldDeviceAction.SendEnvelope` with its bulk flag: bulk (clips) is chunked below control traffic. */
    override fun send(recipientNodeId: UInt?, envelope: ByteArray, isBulkTraffic: Boolean) {
        if (closed) return
        try {
            link.queueEnvelope(recipientNodeId, envelope, isBulkTraffic, nowMilliseconds())
        } catch (rejected: FieldFfiException) {
            // Backpressure or a foreign envelope: count and drop, as the LAN's full queue does.
            envelopesRejectedByLink.incrementAndGet()
            recordError("link refused envelope: ${rejected.detailText()}")
            return
        }
        wakeTransmitter.trySend(Unit)
    }

    fun linkStatus(): FieldRelayLinkStatus = link.status()

    override fun counters(): FieldLanTransportCounters {
        val status = link.status()
        val current = mutableState.value
        return FieldLanTransportCounters(
            connectedPeerCount = if (isHost) current.connectedPhoneCount else if (current.linkReady) 1 else 0,
            connectedBrowserCount = if (isHost) current.connectedBrowserCount else 0,
            envelopesSent = status.envelopesQueued.toLong(),
            envelopesReceived = status.envelopesReceived.toLong(),
            envelopesDroppedQueueFull = envelopesRejectedByLink.value,
            // LAN parity: the joiner client counts "dropped while disconnected" here too.
            envelopesDroppedUnknownRecipient = status.envelopesDroppedLinkNotReady.toLong() + envelopesReceivedWithoutListener.value,
            reconnectAttempts = reconnectAttempts.value,
            lastError = current.lastError,
        )
    }

    /**
     * Stops the socket loop (the relay then tells the others PeerLeft). The
     * link is left to UniFFI's cleaner: the device tick may still call
     * [send] during shutdown and must not hit a destroyed object.
     */
    @Synchronized
    override fun close() {
        closed = true
        listener = null
        connectionJob?.cancel()
        connectionJob = null
        client?.close()
        client = null
    }

    /** Returns the refusal of a refused upgrade, null for any other end of the socket. */
    private suspend fun connectOnce(httpClient: HttpClient): RelayConnectRefusedException? {
        val url = baseUrl.webSocketUrl(relayConnectPathAndQuery(relaySessionName, roleToken, link.connectParameters()))
        try {
            httpClient.webSocket(urlString = url) {
                link.onSocketOpened()
                diagnosticLog("relay socket open: $endpointDescription")
                val writer = launch { transmitUntilCancelled(this@webSocket) }
                try {
                    for (frame in incoming) {
                        when (frame) {
                            is Frame.Text -> handleEventsOf { link.onTextFrame(frame.readText()) }
                            is Frame.Binary -> handleEventsOf { link.onBinaryFrame(frame.readBytes(), nowMilliseconds()) }
                            else -> Unit
                        }
                        wakeTransmitter.trySend(Unit)
                    }
                } finally {
                    writer.cancel()
                }
            }
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (failure: Exception) {
            recordError("relay socket: ${failure.message ?: failure::class.simpleName}")
            // A refused upgrade, possibly wrapped by the engine; anything else
            // (DNS, reset, timeout) is paced by the link's backoff.
            return relayConnectRefusalIn(failure)
        }
        return null
    }

    /** One frame in flight at a time, so a control frame queued now overtakes the next chunk. */
    private suspend fun transmitUntilCancelled(session: DefaultClientWebSocketSession) {
        while (true) {
            while (true) {
                val frame = try {
                    link.pollTransmit(nowMilliseconds())
                } catch (failure: FieldFfiException) {
                    recordError("relay transmit: ${failure.detailText()}")
                    null
                } ?: break
                session.send(Frame.Binary(true, frame))
            }
            withTimeoutOrNull(configuration.transmitIdleWakeIntervalMilliseconds) { wakeTransmitter.receive() }
        }
    }

    /** The link call runs under the lock as well: events of two calls must not be handled in the other order. */
    private fun handleEventsOf(linkCall: () -> List<FieldRelayLinkEvent>) = synchronized(linkEventLock) { handleEvents(linkCall()) }

    private fun handleEvents(events: List<FieldRelayLinkEvent>) {
        if (events.isEmpty()) return
        for (event in events) {
            if (event is FieldRelayLinkEvent.EnvelopeReceived) {
                deliverEnvelope(event.envelope)
                continue
            }
            // The listener first: whoever sees the new state may rely on the device knowing it.
            if (event is FieldRelayLinkEvent.LinkReadyChanged) listener?.let { notifyLinkState(it, event.ready) }
            // The cap never resets within a session: report the first refusal only.
            if (event is FieldRelayLinkEvent.RelaySessionCapReached && !mutableState.value.relaySessionCapReached) listener?.let { notifyRelaySessionCap(it) }
            mutableState.update { applyEvent(it, event) }
            mutableLinkEvents.tryEmit(event)
        }
        val hostPresent = link.status().hostPresent
        mutableState.update { it.copy(hostPresent = hostPresent) }
    }

    private fun applyEvent(current: RelayTransportState, event: FieldRelayLinkEvent): RelayTransportState = when (event) {
        // The welcome lists who is up now: peers that stayed connected across
        // this socket's drop send no fresh PeerJoined.
        is FieldRelayLinkEvent.Connected ->
            current.copy(socketWelcomed = true, hostPresent = event.hostPresent, connectedPeerIds = event.connectedPeerIds.toSet())
        is FieldRelayLinkEvent.Disconnected -> current.copy(socketWelcomed = false, hostPresent = false, connectedPeerIds = emptySet())
        is FieldRelayLinkEvent.LinkReadyChanged -> current.copy(linkReady = event.ready)
        is FieldRelayLinkEvent.PeerJoined -> current.copy(connectedPeerIds = current.connectedPeerIds + event.peerId)
        is FieldRelayLinkEvent.PeerLeft -> current.copy(connectedPeerIds = current.connectedPeerIds - event.peerId)
        is FieldRelayLinkEvent.BrowserPeerRecognised -> current.copy(browserPeerIds = current.browserPeerIds + event.peerId)
        FieldRelayLinkEvent.JoinCodeExchangeStarted -> current.copy(joinerAdmission = RelayJoinerAdmission.EXCHANGING)
        FieldRelayLinkEvent.JoinCodeAccepted -> current.copy(joinerAdmission = RelayJoinerAdmission.ACCEPTED)
        is FieldRelayLinkEvent.JoinCodeRejected -> current.copy(joinerAdmission = RelayJoinerAdmission.REJECTED)
        is FieldRelayLinkEvent.FrameRejectedByRelay -> current.copy(lastError = "relay rejected frame: ${event.reason}")
        FieldRelayLinkEvent.RelaySessionCapReached -> current.copy(relaySessionCapReached = true)
        is FieldRelayLinkEvent.HostAdmittedJoinerByCode,
        is FieldRelayLinkEvent.HostJoinAttemptFailed,
        FieldRelayLinkEvent.HostJoinCodeExhausted,
        is FieldRelayLinkEvent.EnvelopeReceived -> current
    }

    private fun deliverEnvelope(envelope: ByteArray) {
        val currentListener = listener
        if (currentListener == null) {
            envelopesReceivedWithoutListener.incrementAndGet()
            return
        }
        try {
            currentListener.onEnvelopeReceived(envelope)
        } catch (failure: RuntimeException) {
            // A closed device during shutdown must not kill the socket loop.
            recordError("device rejected envelope: ${failure.message}")
        }
    }

    private fun notifyLinkState(target: FieldSessionTransportListener, linkUp: Boolean) {
        try {
            target.onLinkStateChanged(linkUp)
        } catch (failure: RuntimeException) {
            recordError("device rejected link change: ${failure.message}")
        }
    }

    private fun notifyRelaySessionCap(target: FieldSessionTransportListener) {
        try {
            target.onRelaySessionCapReached()
        } catch (failure: RuntimeException) {
            recordError("device rejected relay cap: ${failure.message}")
        }
    }

    private fun recordError(message: String) {
        mutableState.update { it.copy(lastError = message) }
        diagnosticLog(message)
    }

    private fun nowMilliseconds(): ULong = clockOrigin.elapsedNow().inWholeMilliseconds.toULong()
}
