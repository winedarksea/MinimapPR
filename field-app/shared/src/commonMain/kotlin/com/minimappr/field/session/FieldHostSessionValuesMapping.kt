package com.minimappr.field.session

import com.minimappr.field.ffi.FieldSessionSettings
import com.minimappr.field.ffi.defaultFieldPhoneClassifierChainJson
import com.minimappr.field.ffi.parseFieldPhoneClassifierChain
import com.minimappr.field.ui.settings.ClassifierChainMemberSummary
import com.minimappr.field.ui.settings.FieldHostSessionValues

/**
 * The host's session settings as a joiner's Settings screen shows them.
 * The wire carries enabled model ids + thresholds, not a chain document, so
 * the rows are the default chain's members with the host's values laid on
 * top: a member the host did not list is off (U3's contract).
 */
fun FieldSessionSettings.toFieldHostSessionValues(
    defaultChainJson: String = defaultFieldPhoneClassifierChainJson(),
): FieldHostSessionValues {
    val hostMembersByModelId = classifierMembers.associateBy { it.classifierModelId }
    val rows = parseFieldPhoneClassifierChain(defaultChainJson).members.map { member ->
        val hostMember = hostMembersByModelId[member.classifierModelId]
        ClassifierChainMemberSummary(
            memberId = member.memberId,
            parentMemberId = member.parentMemberId,
            switchedOn = hostMember != null,
            // The host lists only members that run (`classifier_members` = enabled, in chain order).
            enabled = hostMember != null,
            minimumConfidence = hostMember?.minConfidence?.toDouble() ?: member.minConfidence,
        )
    }
    return FieldHostSessionValues(
        scheduleMode = scheduleMode,
        periodicRoundIntervalMs = periodicRoundIntervalMs.toLong(),
        waveformKind = waveform.kind,
        bandLowHz = waveform.bandLowHz,
        bandHighHz = waveform.bandHighHz,
        airTemperatureC = airTemperatureC,
        classifierMembers = rows,
    )
}
