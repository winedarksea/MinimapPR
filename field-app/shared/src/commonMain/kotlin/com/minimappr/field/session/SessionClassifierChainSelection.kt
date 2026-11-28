package com.minimappr.field.session

import com.minimappr.field.ffi.FieldChainMember
import com.minimappr.field.ffi.FieldSessionClassifierMember
import com.minimappr.field.ffi.defaultFieldPhoneClassifierChainJson
import com.minimappr.field.ffi.fieldPhoneChainSessionMembers
import com.minimappr.field.ffi.parseFieldPhoneClassifierChain
import com.minimappr.field.ffi.setChainMemberEnabled
import com.minimappr.field.models.FieldChainMemberModelState
import com.minimappr.field.models.FieldModelFileState

/**
 * The classifier chain a run uses, from its launch parameters: the saved
 * chain (UI) or the Rust default (scripts), with the `models` extra's
 * selection applied on top. This is the single place I2's chain runtime and
 * the host's published session members read the enabled set from.
 *
 * `models` semantics: exactly the listed members are switched on, every
 * other member off. A chain stage runs only when its parent does too
 * (`FieldChainMember.enabled`), so drone detection is `yamnet,drone_head`.
 * Unknown tokens fail the launch rather than being ignored.
 */
fun SessionLaunchParameters.effectiveClassifierChainJson(): String {
    val baseChainJson = classifierChainJson ?: defaultFieldPhoneClassifierChainJson()
    val selection = enabledClassifierMembers ?: return baseChainJson
    val chainMembers = parseFieldPhoneClassifierChain(baseChainJson).members
    val selectedMemberIds = selection.map { token -> chainMemberIdForSelectionToken(token, chainMembers) }.toSet()
    return chainMembers.fold(baseChainJson) { chainJson, member ->
        setChainMemberEnabled(chainJson, member.memberId, member.memberId in selectedMemberIds)
    }
}

/** Member ids of the chain members that will actually run (switched on, parent too). */
fun enabledClassifierMemberIds(chainJson: String): List<String> =
    parseFieldPhoneClassifierChain(chainJson).members.filter { it.enabled }.map { it.memberId }

/** What a host (or solo) publishes as `session_classifier_members`. */
fun hostSessionClassifierMembers(chainJson: String): List<FieldSessionClassifierMember> = fieldPhoneChainSessionMembers(chainJson)

/**
 * `FieldDeviceSetup.available_classifier_model_ids`: wire model ids of the
 * members whose files are all ready on this phone (any source), mapped
 * through the chain's member → model id registry.
 */
fun availableClassifierModelIds(memberStates: List<FieldChainMemberModelState>, chainJson: String): List<UShort> {
    val modelIdByMemberId = parseFieldPhoneClassifierChain(chainJson).members.associate { it.memberId to it.classifierModelId }
    return memberStates
        .filter { it.state is FieldModelFileState.Ready }
        .mapNotNull { modelIdByMemberId[it.memberId] }
        .distinct()
        .sorted()
}

private fun chainMemberIdForSelectionToken(token: String, chainMembers: List<FieldChainMember>): String {
    val trimmed = token.trim()
    val byMemberId = chainMembers.firstOrNull { it.memberId.equals(trimmed, ignoreCase = true) }
    val byModelId = trimmed.toUShortOrNull()?.let { modelId -> chainMembers.firstOrNull { it.classifierModelId == modelId } }
    val matched = byMemberId ?: byModelId
    requireNotNull(matched) {
        "unknown classifier member '$trimmed' in models; known: " +
            chainMembers.joinToString { "${it.memberId} (${it.classifierModelId})" }
    }
    return matched.memberId
}
