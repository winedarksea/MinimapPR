package com.minimappr.field.classify

import com.minimappr.field.FieldClassifierConfiguration
import com.minimappr.field.capture.DropWhileBusyBackpressureGate
import com.minimappr.field.recording.DiscardingFieldRunEventLog
import com.minimappr.field.recording.FieldRunEventLog
import com.minimappr.field.recording.FieldRunEventTypes
import com.minimappr.field.ffi.FieldRescoreFailure
import com.minimappr.field.session.FieldSourceRescoreRequest
import com.minimappr.field.session.FieldSourceRescoreResult
import kotlinx.coroutines.flow.StateFlow
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.atomic.AtomicInteger

private const val WORKER_THREAD_NAME = "field-classifier"

/**
 * Runs the classifier chain on one dedicated thread.
 *
 * [offerWindow] never blocks: while a window is in flight, newer windows are
 * dropped and counted ([DropWhileBusyBackpressureGate]) rather than queued, so
 * a slow phone falls behind by skipping windows, never by stalling capture or
 * the device tick. Each accepted window runs the plan's members in turn
 * (BirdNET, then YAMNet → drone head); the plan is read per window, so a
 * joiner adopting the host's settings, or a threshold change, applies on the
 * next window. PCM is fetched on the worker thread per model, so the capture
 * thread never copies, resamples or decodes it.
 *
 * The worker thread owns every model's lifecycle: a member loads lazily on
 * its first window, is released when it leaves the plan, and all are released
 * on exit (also when the loop dies), so stop never frees a model under a
 * running inference. A throw from a PCM fetch, a model or [onWindowClassified]
 * is counted and logged; it never ends the thread or leaves the gate held.
 *
 * Host rescore requests ([offerRescore]) run on the same thread (it owns
 * the models) from their own bounded slots, never dropped behind a window.
 *
 * One worker per run: [start] once, [stop] once.
 */
class FieldClassificationWorker(
    private val planSource: FieldClassifierChainPlanSource,
    private val stageFactory: FieldClassifierChainStageFactory,
    private val configuration: FieldClassifierConfiguration,
    chainConfiguration: FieldClassifierChainConfiguration = FieldClassifierChainConfiguration(),
    eventLog: FieldRunEventLog = DiscardingFieldRunEventLog,
    /** Called on the worker thread once per classified member per window (also with no reported species). Throws are counted, not fatal. */
    private val onWindowClassified: (FieldWindowClassificationReport) -> Unit = {},
    private val monotonicNanoTime: () -> Long = System::nanoTime,
    /** The session's regional list for BirdNET members, read once per window. */
    birdnetRowAdmission: () -> FieldSpeciesRowAdmission = { FieldSpeciesRowAdmission.ALL },
    /**
     * Called on the worker thread once per model whose load failed (never
     * retried), so the session drops it from this phone's runnable models
     * and the host re-deals its rota duty. Throws are logged, not fatal.
     */
    private val onClassifierModelLoadFailed: (UShort) -> Unit = {},
    private val backpressureGate: DropWhileBusyBackpressureGate = DropWhileBusyBackpressureGate(),
) {
    /** BirdNET alone, gated at [FieldClassifierConfiguration.reportScoreThreshold]: the pre-chain worker. */
    constructor(
        classifier: FieldSpeciesClassifier,
        configuration: FieldClassifierConfiguration,
        eventLog: FieldRunEventLog = DiscardingFieldRunEventLog,
        onWindowClassified: (FieldWindowClassificationReport) -> Unit = {},
        monotonicNanoTime: () -> Long = System::nanoTime,
    ) : this(
        FieldClassifierChainPlanSource.fixed(FieldClassifierChainPlan.birdnetOnly(configuration.reportScoreThreshold.toDouble())),
        { FieldClassifierChainStage.Species(classifier) },
        configuration,
        FieldClassifierChainConfiguration(),
        eventLog,
        onWindowClassified,
        monotonicNanoTime,
    )

    private sealed interface WorkItem

    private class PendingWindow(
        val windowKey: FieldClassificationWindowKey,
        val offDutyClassifierModelIds: Set<UShort>,
        val pcmProvider: FieldClassificationWindowPcmProvider,
        val offeredAtNanoTime: Long,
    ) : WorkItem

    private class PendingRescore(val request: FieldSourceRescoreRequest, val onResult: (FieldSourceRescoreResult) -> Unit) : WorkItem

    // Unbounded only in type: the gate admits one window at a time,
    // [pendingRescoreCount] bounds rescores; the extra slot is the stop sentinel.
    private val handoffQueue = LinkedBlockingQueue<WorkItem>()
    private val pendingRescoreCount = AtomicInteger(0)
    // Admission and shutdown take this, so no rescore is queued behind the
    // stop sentinel (or after the loop died) where nothing would answer it.
    private val rescoreAdmissionLock = Any()
    private val rescoreRunner = FieldClassifierRescoreRunner(configuration, birdnetRowAdmission)
    private val stopSentinel = PendingWindow(FieldClassificationWindowKey(-1, 0), emptySet(), { FloatArray(0) }, 0)
    private val recorder = FieldClassifierChainStatusRecorder(eventLog) { backpressureGate.droppedWindowCount }
    private val memberRunner = FieldClassifierChainMemberRunner(configuration, chainConfiguration, monotonicNanoTime, birdnetRowAdmission)
    private val eventLog = eventLog

    // Touched by start() before the thread exists, then only by the worker thread.
    private val stagesByMemberId = LinkedHashMap<String, FieldClassifierChainStage>()
    private val loadFailureReportedModelIds = HashSet<UShort>()
    private var lastPlan = FieldClassifierChainPlan.EMPTY

    @Volatile
    private var acceptingWindows = false
    private var workerThread: Thread? = null

    val status: StateFlow<FieldClassifierStatus> = recorder.status

    /** Reads the plan once (on the caller's thread) to publish each member's availability, then starts the thread. */
    fun start() {
        check(workerThread == null) { "worker already started" }
        val plan = planSource.currentPlan()
        synchronizeStages(plan)
        recorder.applyPlan(plan)
        for (member in plan.members) recorder.publishMemberAvailability(member, idleAvailability(member, plan), force = true)
        acceptingWindows = true
        workerThread = Thread(::runWorkerLoop, WORKER_THREAD_NAME).apply {
            isDaemon = true
            start()
        }
    }

    /**
     * Hands a window to the chain unless one is already in flight.
     * [pcmProvider] runs later on the worker thread, only for an accepted
     * window, once per member model that is ready, so neither a dropped
     * window nor the caller's thread pays for the PCM. It must still find the
     * window buffered then (the rolling buffer outlasts one chain run by far);
     * if it throws, that member counts the window in `pcmUnavailableWindowCount`.
     * Returns true if accepted.
     */
    fun offerWindow(windowKey: FieldClassificationWindowKey, pcmProvider: FieldClassificationWindowPcmProvider): Boolean =
        offerWindow(windowKey, emptySet(), pcmProvider)

    /**
     * As above, skipping [offDutyClassifierModelIds] on this window only (the
     * host's rota gives them to a clump partner); their models stay loaded.
     */
    fun offerWindow(
        windowKey: FieldClassificationWindowKey,
        offDutyClassifierModelIds: Set<UShort>,
        pcmProvider: FieldClassificationWindowPcmProvider,
    ): Boolean {
        if (!acceptingWindows) return false
        if (!backpressureGate.tryAcquire()) {
            val dropped = backpressureGate.droppedWindowCount
            recorder.update { it.copy(droppedBusyWindowCount = dropped) }
            eventLog.append(FieldRunEventTypes.CLASSIFICATION_DROP) {
                put("first_device_sample_index", windowKey.firstDeviceSampleIndex)
                put("dropped_busy_total", dropped)
            }
            return false
        }
        recorder.update { it.copy(acceptedWindowCount = backpressureGate.acceptedWindowCount, windowInFlight = true) }
        handoffQueue.put(PendingWindow(windowKey, offDutyClassifierModelIds, pcmProvider, monotonicNanoTime()))
        return true
    }

    /**
     * Queues a host rescore unless [FieldClassifierConfiguration.rescoreQueueCapacity]
     * are already waiting (then [onResult] gets Busy at once). Never blocks;
     * a window in flight does not refuse it. [onResult] runs once.
     */
    fun offerRescore(request: FieldSourceRescoreRequest, onResult: (FieldSourceRescoreResult) -> Unit) {
        val refusal: FieldRescoreFailure? = synchronized(rescoreAdmissionLock) {
            when {
                !acceptingWindows -> FieldRescoreFailure.MODEL_UNAVAILABLE
                pendingRescoreCount.get() >= configuration.rescoreQueueCapacity -> FieldRescoreFailure.BUSY
                else -> {
                    pendingRescoreCount.incrementAndGet()
                    handoffQueue.put(PendingRescore(request, onResult))
                    null
                }
            }
        }
        // Outside the lock: the answer calls back into the session.
        if (refusal != null) onResult(FieldSourceRescoreResult.Failed(refusal))
    }

    /** Stops accepting windows, waits (bounded) for the in-flight one; models are released by the worker thread. */
    fun stop() {
        val thread = workerThread ?: return
        synchronized(rescoreAdmissionLock) {
            acceptingWindows = false
            handoffQueue.put(stopSentinel)
        }
        thread.join(configuration.workerStopJoinTimeoutMilliseconds)
    }

    private fun runWorkerLoop() {
        try {
            while (true) {
                val item = handoffQueue.take()
                if (item === stopSentinel) break
                if (item is PendingRescore) {
                    processRescore(item)
                    continue
                }
                val pending = item as PendingWindow
                try {
                    processWindow(pending)
                } catch (unexpected: Exception) {
                    // Last line of defence: one bad window must not end the worker.
                    recorder.recordUnexpectedWindowFailure(pending.windowKey, unexpected)
                } finally {
                    // Free before the status says so, or a window offered on seeing it would be dropped. The status
                    // reads the gate at each attempt to write, so it cannot hide a window accepted in between.
                    backpressureGate.release()
                    recorder.update { it.copy(windowInFlight = backpressureGate.isBusy) }
                }
            }
        } finally {
            val unanswered = synchronized(rescoreAdmissionLock) {
                acceptingWindows = false
                generateSequence { handoffQueue.poll() }.filterIsInstance<PendingRescore>().toList()
            }
            // Only if the loop died: a clean stop answered everything before the sentinel.
            for (pending in unanswered) {
                pendingRescoreCount.decrementAndGet()
                answerRescore(pending, FieldSourceRescoreResult.Failed(FieldRescoreFailure.MODEL_UNAVAILABLE))
            }
            releaseAllStages()
        }
    }

    private fun processRescore(pending: PendingRescore) {
        val result = try {
            val plan = planSource.currentPlan()
            synchronizeStages(plan)
            recorder.applyPlan(plan)
            val member = plan.members.firstOrNull { it.classifierModelId == pending.request.classifierModelId }
            val stage = member?.let { stagesByMemberId[it.memberId] } as? FieldClassifierChainStage.Species
            val ready = stage?.takeIf { it.model.ensureLoaded() is FieldClassifierAvailability.Ready }
            rescoreRunner.run(pending.request, ready)
        } catch (unexpected: Exception) {
            FieldSourceRescoreResult.Failed(FieldRescoreFailure.MODEL_UNAVAILABLE)
        } finally {
            pendingRescoreCount.decrementAndGet()
        }
        answerRescore(pending, result)
    }

    private fun answerRescore(pending: PendingRescore, result: FieldSourceRescoreResult) {
        try {
            pending.onResult(result)
        } catch (callbackFailure: Exception) {
            // e.g. report_window_rescore refusing after the session closed.
            eventLog.append(FieldRunEventTypes.CLASSIFIER_STATE) { put("rescore_report_failed", callbackFailure.toString()) }
        }
    }

    private fun processWindow(pending: PendingWindow) {
        val plan = planSource.currentPlan()
        synchronizeStages(plan)
        recorder.applyPlan(plan)
        if (plan.members.isEmpty()) {
            recorder.logEmptyPlanWindow(pending.windowKey)
            recorder.recordWindow(emptyList(), anyReportFailed = false)
            return
        }
        val window = FieldChainWindowContext(pending.windowKey, pending.offeredAtNanoTime, pending.pcmProvider)
        val outcomes = ArrayList<FieldChainMemberWindowOutcome>()
        var anyReportFailed = false
        for (member in plan.membersOnDuty(pending.offDutyClassifierModelIds)) {
            val outcome = runMember(member, plan, window)
            outcomes += outcome
            recorder.recordMemberOutcome(pending.windowKey, member, outcome)
            if (outcome is FieldChainMemberWindowOutcome.Classified) {
                try {
                    onWindowClassified(outcome.report)
                } catch (callbackFailure: Exception) {
                    // e.g. report_classification refusing, or a destroyed FFI object racing close.
                    anyReportFailed = true
                    recorder.recordMemberReportFailed(pending.windowKey, member, callbackFailure)
                }
            }
        }
        recorder.recordWindow(outcomes, anyReportFailed)
    }

    private fun runMember(member: FieldClassifierChainMemberPlan, plan: FieldClassifierChainPlan, window: FieldChainWindowContext): FieldChainMemberWindowOutcome {
        val parentUnavailable = parentUnavailability(member, plan)
        if (parentUnavailable == null && member.parentMemberId != null && member.parentMemberId !in window.embeddingsByMemberId) {
            // The parent ran but produced nothing this window: skip without loading this stage.
            return FieldChainMemberWindowOutcome.Skipped(FieldClassifierChainMemberRunner.PARENT_OUTPUT_UNAVAILABLE_REASON)
        }
        val stage = stagesByMemberId.getValue(member.memberId)
        val availability = parentUnavailable ?: when (val current = stage.model.currentAvailability()) {
            // A failed load is not retried per window: reloading a large model
            // every 3 s would only repeat the failure and thrash memory.
            is FieldClassifierAvailability.LoadFailed, is FieldClassifierAvailability.Ready -> current
            // Missing is re-checked each window so a model pushed or downloaded mid-run is picked up.
            else -> stage.model.ensureLoaded()
        }
        recorder.publishMemberAvailability(member, availability)
        if (availability is FieldClassifierAvailability.LoadFailed) reportLoadFailureOnce(member)
        if (availability !is FieldClassifierAvailability.Ready) return FieldChainMemberWindowOutcome.Skipped(availability.wireName)
        return memberRunner.run(member, stage, window)
    }

    private fun reportLoadFailureOnce(member: FieldClassifierChainMemberPlan) {
        if (!loadFailureReportedModelIds.add(member.classifierModelId)) return
        try {
            onClassifierModelLoadFailed(member.classifierModelId)
        } catch (callbackFailure: Exception) {
            // e.g. a destroyed FFI object racing close: the session is ending anyway.
            eventLog.append(FieldRunEventTypes.CLASSIFIER_STATE) {
                put("member_id", member.memberId)
                put("load_failure_report_failed", callbackFailure.toString())
            }
        }
    }

    /** A chain stage whose parent is not in this phone's plan can never run. */
    private fun parentUnavailability(member: FieldClassifierChainMemberPlan, plan: FieldClassifierChainPlan): FieldClassifierAvailability? {
        val parentMemberId = member.parentMemberId ?: return null
        return if (plan.members.any { it.memberId == parentMemberId }) null else FieldClassifierAvailability.ParentMemberUnavailable(parentMemberId)
    }

    private fun idleAvailability(member: FieldClassifierChainMemberPlan, plan: FieldClassifierChainPlan): FieldClassifierAvailability =
        parentUnavailability(member, plan) ?: stagesByMemberId.getValue(member.memberId).model.currentAvailability()

    /** Creates stages for new members; releases and forgets members that left the plan. */
    private fun synchronizeStages(plan: FieldClassifierChainPlan) {
        lastPlan = plan
        val planMemberIds = plan.members.map { it.memberId }.toSet()
        val departed = stagesByMemberId.keys.filter { it !in planMemberIds }
        for (memberId in departed) stagesByMemberId.remove(memberId)?.model?.release()
        for (member in plan.members) stagesByMemberId.getOrPut(member.memberId) { stageFactory.stageFor(member) }
    }

    private fun releaseAllStages() {
        for (stage in stagesByMemberId.values) stage.model.release()
        // After release each model reports its idle state (e.g. ModelPresentNotLoaded).
        // The last plan, not a fresh read: the session may already be closed.
        for (member in lastPlan.members) recorder.publishMemberAvailability(member, idleAvailability(member, lastPlan))
    }
}
