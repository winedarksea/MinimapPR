package com.minimappr.field.classify

import com.minimappr.field.recording.FieldRunEventLog
import com.minimappr.field.recording.FieldRunEventTypes
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

/**
 * Owns [FieldClassifierStatus] and the classifier lines of events.jsonl.
 * Member counters are kept per member id across plan changes, so a member
 * switched off and on again keeps its history; the status lists only the
 * current plan's members. Window-level aggregation rules are documented on
 * [FieldClassifierStatus]. Member methods run on the classifier thread; the
 * busy-drop counters may be bumped from the capture thread (CAS updates).
 */
internal class FieldClassifierChainStatusRecorder(
    private val eventLog: FieldRunEventLog,
    private val droppedBusyWindowTotal: () -> Long,
) {
    private val mutableStatus = MutableStateFlow(FieldClassifierStatus())
    private val memberStatusById = LinkedHashMap<String, FieldChainMemberClassifierStatus>()
    private val memberInferenceTotalMillisecondsById = HashMap<String, Double>()
    private var chainInferenceTotalMilliseconds = 0.0
    private var currentPlanMemberIds: List<String> = emptyList()

    val status: StateFlow<FieldClassifierStatus> = mutableStatus.asStateFlow()

    fun update(transform: (FieldClassifierStatus) -> FieldClassifierStatus) = mutableStatus.update(transform)

    /** The plan for this window; publishes the member list and the top-level availability. */
    fun applyPlan(plan: FieldClassifierChainPlan) {
        currentPlanMemberIds = plan.members.map { it.memberId }
        for (member in plan.members) {
            memberStatusById.getOrPut(member.memberId) { FieldChainMemberClassifierStatus(member.memberId, member.classifierModelId) }
        }
        publishMembers()
    }

    fun memberAvailability(memberId: String): FieldClassifierAvailability? = memberStatusById[memberId]?.availability

    /** Logs a CLASSIFIER_STATE line when [availability] differs from the member's last one (or [force]). */
    fun publishMemberAvailability(member: FieldClassifierChainMemberPlan, availability: FieldClassifierAvailability, force: Boolean = false) {
        val previous = memberStatusById.getValue(member.memberId)
        if (!force && previous.availability == availability) return
        memberStatusById[member.memberId] = previous.copy(availability = availability)
        publishMembers()
        eventLog.append(FieldRunEventTypes.CLASSIFIER_STATE) {
            put("state", availability.wireName)
            put("member_id", member.memberId)
            put("classifier_model_id", member.classifierModelId.toInt())
            when (availability) {
                is FieldClassifierAvailability.Ready -> put("model_load_ms", availability.modelLoadMilliseconds)
                is FieldClassifierAvailability.ModelMissing -> putStrings("missing_files", availability.missingFilePaths)
                is FieldClassifierAvailability.LoadFailed -> put("reason", availability.reason)
                is FieldClassifierAvailability.ParentMemberUnavailable -> put("parent_member_id", availability.parentMemberId)
                FieldClassifierAvailability.ModelPresentNotLoaded, FieldClassifierAvailability.NoChainMembers -> Unit
            }
        }
    }

    fun recordMemberOutcome(windowKey: FieldClassificationWindowKey, member: FieldClassifierChainMemberPlan, outcome: FieldChainMemberWindowOutcome) {
        val previous = memberStatusById.getValue(member.memberId)
        memberStatusById[member.memberId] = when (outcome) {
            is FieldChainMemberWindowOutcome.Classified -> classifiedMemberStatus(previous, outcome.report)
            is FieldChainMemberWindowOutcome.Skipped -> previous.copy(skippedUnavailableWindowCount = previous.skippedUnavailableWindowCount + 1)
            is FieldChainMemberWindowOutcome.PcmUnavailable -> previous.copy(pcmUnavailableWindowCount = previous.pcmUnavailableWindowCount + 1)
            is FieldChainMemberWindowOutcome.Failed -> previous.copy(failedWindowCount = previous.failedWindowCount + 1)
        }
        publishMembers()
        eventLog.append(FieldRunEventTypes.CLASSIFICATION_WINDOW) {
            put("first_device_sample_index", windowKey.firstDeviceSampleIndex)
            put("member_id", member.memberId)
            put("classifier_model_id", member.classifierModelId.toInt())
            when (outcome) {
                is FieldChainMemberWindowOutcome.Classified -> {
                    val report = outcome.report
                    val top = report.rankedSpecies.firstOrNull()
                    put("device_sample_count", windowKey.deviceSampleCount)
                    put("outcome", "classified")
                    put("inference_ms", report.inferenceMilliseconds)
                    put("queue_wait_ms", report.queueWaitMilliseconds)
                    put("top_label_id", top?.labelId)
                    put("top_common_name", top?.commonName)
                    put("top_score", top?.score)
                    put("reported_count", report.reportedSpecies.size)
                    put("uncertain_count", report.uncertainSpecies.size)
                }
                is FieldChainMemberWindowOutcome.Skipped -> put("outcome", "skipped_${outcome.reasonWireName}")
                is FieldChainMemberWindowOutcome.PcmUnavailable -> {
                    put("outcome", "pcm_unavailable")
                    put("error", outcome.failure.toString())
                }
                is FieldChainMemberWindowOutcome.Failed -> {
                    put("outcome", "failed")
                    put("error", outcome.failure.toString())
                }
            }
            put("dropped_busy_total", droppedBusyWindowTotal())
        }
    }

    fun recordMemberReportFailed(windowKey: FieldClassificationWindowKey, member: FieldClassifierChainMemberPlan, failure: Throwable) {
        val previous = memberStatusById.getValue(member.memberId)
        memberStatusById[member.memberId] = previous.copy(reportFailedWindowCount = previous.reportFailedWindowCount + 1)
        publishMembers()
        logWindowFailure(windowKey, "report_failed", failure, member)
    }

    /** Window-level counters once every member ran (see [FieldClassifierStatus]). */
    fun recordWindow(outcomes: List<FieldChainMemberWindowOutcome>, anyReportFailed: Boolean) {
        val classifiedReports = outcomes.filterIsInstance<FieldChainMemberWindowOutcome.Classified>().map { it.report }
        val chainInferenceMilliseconds = classifiedReports.sumOf { it.inferenceMilliseconds }
        if (classifiedReports.isNotEmpty()) chainInferenceTotalMilliseconds += chainInferenceMilliseconds
        mutableStatus.update { previous ->
            var next = previous
            if (classifiedReports.isNotEmpty()) {
                val classifiedCount = previous.classifiedWindowCount + 1
                next = next.copy(
                    classifiedWindowCount = classifiedCount,
                    lastInferenceMilliseconds = chainInferenceMilliseconds,
                    maximumInferenceMilliseconds = maxOf(previous.maximumInferenceMilliseconds ?: 0.0, chainInferenceMilliseconds),
                    meanInferenceMilliseconds = chainInferenceTotalMilliseconds / classifiedCount,
                    lastReport = classifiedReports.last(),
                )
            }
            if (outcomes.isEmpty() || outcomes.all { it is FieldChainMemberWindowOutcome.Skipped }) {
                next = next.copy(skippedUnavailableWindowCount = next.skippedUnavailableWindowCount + 1)
            }
            if (outcomes.any { it is FieldChainMemberWindowOutcome.Failed }) next = next.copy(failedWindowCount = next.failedWindowCount + 1)
            if (outcomes.any { it is FieldChainMemberWindowOutcome.PcmUnavailable }) {
                next = next.copy(pcmUnavailableWindowCount = next.pcmUnavailableWindowCount + 1)
            }
            if (anyReportFailed) next = next.copy(reportFailedWindowCount = next.reportFailedWindowCount + 1)
            next
        }
    }

    /** An accepted window with no members to run (empty plan). */
    fun logEmptyPlanWindow(windowKey: FieldClassificationWindowKey) {
        eventLog.append(FieldRunEventTypes.CLASSIFICATION_WINDOW) {
            put("first_device_sample_index", windowKey.firstDeviceSampleIndex)
            put("outcome", "skipped_${FieldClassifierAvailability.NoChainMembers.wireName}")
            put("dropped_busy_total", droppedBusyWindowTotal())
        }
    }

    /** Last line of defence: something outside a member threw (plan source, stage factory). */
    fun recordUnexpectedWindowFailure(windowKey: FieldClassificationWindowKey, failure: Throwable) {
        mutableStatus.update { it.copy(failedWindowCount = it.failedWindowCount + 1) }
        logWindowFailure(windowKey, "failed", failure, member = null)
    }

    private fun logWindowFailure(windowKey: FieldClassificationWindowKey, outcome: String, failure: Throwable, member: FieldClassifierChainMemberPlan?) {
        eventLog.append(FieldRunEventTypes.CLASSIFICATION_WINDOW) {
            put("first_device_sample_index", windowKey.firstDeviceSampleIndex)
            member?.let {
                put("member_id", it.memberId)
                put("classifier_model_id", it.classifierModelId.toInt())
            }
            put("outcome", outcome)
            put("error", failure.toString())
        }
    }

    private fun classifiedMemberStatus(previous: FieldChainMemberClassifierStatus, report: FieldWindowClassificationReport): FieldChainMemberClassifierStatus {
        val total = (memberInferenceTotalMillisecondsById[previous.memberId] ?: 0.0) + report.inferenceMilliseconds
        memberInferenceTotalMillisecondsById[previous.memberId] = total
        val classifiedCount = previous.classifiedWindowCount + 1
        return previous.copy(
            classifiedWindowCount = classifiedCount,
            windowsWithDetectionsCount = previous.windowsWithDetectionsCount + if (report.reportedSpecies.isEmpty() && report.uncertainSpecies.isEmpty()) 0 else 1,
            lastInferenceMilliseconds = report.inferenceMilliseconds,
            maximumInferenceMilliseconds = maxOf(previous.maximumInferenceMilliseconds ?: 0.0, report.inferenceMilliseconds),
            meanInferenceMilliseconds = total / classifiedCount,
            lastReport = report,
        )
    }

    private fun publishMembers() {
        val members = currentPlanMemberIds.map { memberStatusById.getValue(it) }
        val availability = members.firstOrNull()?.availability ?: FieldClassifierAvailability.NoChainMembers
        mutableStatus.update { it.copy(members = members, availability = availability) }
    }
}
