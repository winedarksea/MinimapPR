package com.minimappr.field.classify

import com.minimappr.field.json.JsonObjectBuilder

/**
 * Additive per-member block for the classifier JSON (SESSION_PICTURE
 * `classifier`): `"members": [{member_id, classifier_model_id, state,
 * windows_*, latency_ms_*}]`. Existing keys keep their meaning; integration
 * adds `putClassifierChainMembers(status)` to `FieldSessionPictureJson.classifierBlock`.
 */
fun JsonObjectBuilder.putClassifierChainMembers(status: FieldClassifierStatus) {
    putObjects(CLASSIFIER_MEMBERS_KEY, status.members.map { member -> { classifierChainMember(member) } })
}

const val CLASSIFIER_MEMBERS_KEY = "members"

private fun JsonObjectBuilder.classifierChainMember(member: FieldChainMemberClassifierStatus) {
    put("member_id", member.memberId)
    put("classifier_model_id", member.classifierModelId.toInt())
    put("state", member.availability.wireName)
    put("windows_classified", member.classifiedWindowCount)
    put("windows_with_detections", member.windowsWithDetectionsCount)
    put("windows_skipped_unavailable", member.skippedUnavailableWindowCount)
    put("windows_failed", member.failedWindowCount)
    put("windows_pcm_unavailable", member.pcmUnavailableWindowCount)
    put("windows_report_failed", member.reportFailedWindowCount)
    put("latency_ms_last", member.lastInferenceMilliseconds)
    put("latency_ms_mean", member.meanInferenceMilliseconds)
    put("latency_ms_max", member.maximumInferenceMilliseconds)
    (member.availability as? FieldClassifierAvailability.ModelMissing)?.let { putStrings("missing_files", it.missingFilePaths) }
}
