package com.minimappr.field.session

import com.minimappr.field.ffi.FieldChainMember
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.ffi.FieldSessionClassifierMember
import com.minimappr.field.ffi.classifierModelIdsForSoundCategories
import com.minimappr.field.ffi.defaultFieldPhoneClassifierChainJson
import com.minimappr.field.ffi.fieldPhoneChainSessionMembers
import com.minimappr.field.ffi.parseFieldPhoneClassifierChain
import com.minimappr.field.ffi.setChainMemberEnabled
import com.minimappr.field.models.FieldChainMemberModelState
import com.minimappr.field.models.FieldModelFileState
import com.minimappr.field.settings.DEFAULT_REPORTABLE_SOUND_CATEGORIES
import com.minimappr.field.settings.FieldSoundCategoryWireNames
import com.minimappr.field.settings.orderedSoundCategories

/**
 * The classifier chain a run uses, from its launch parameters: the saved
 * chain (UI) or the Rust default (scripts). Which members run follows from
 * the run's sound categories ([effectiveReportableSoundCategories]), so a
 * member switched off in an older saved chain can never leave a selected
 * category without its model (the host would refuse to start); the chain
 * keeps only thresholds. The `models` extra, when given, overrides that
 * selection exactly. This is the single place I2's chain runtime and the
 * host's published session members read the enabled set from.
 *
 * `models` semantics: exactly the listed members are switched on, every
 * other member off. A chain stage runs only when its parent does too
 * (`FieldChainMember.enabled`), so drone detection is `yamnet,drone_head`.
 * Unknown tokens fail the launch rather than being ignored.
 */
fun SessionLaunchParameters.effectiveClassifierChainJson(): String {
    val baseChainJson = classifierChainJson ?: defaultFieldPhoneClassifierChainJson()
    val selection = enabledClassifierMembers ?: return chainJsonForSoundCategories(baseChainJson, effectiveReportableSoundCategories())
    return chainJsonWithExactlyTheseMembers(baseChainJson, selection)
}

/**
 * What the run reports: the launch's categories (UI: the saved selection;
 * the `sound_categories` extra), else for a scripted `models` selection the
 * categories its models fully cover, else birds. A `models` selection that
 * covers no category fails the launch rather than starting a host the core
 * would refuse.
 */
fun SessionLaunchParameters.effectiveReportableSoundCategories(): List<FieldReportableSoundCategory> {
    reportableSoundCategories?.let { categories ->
        require(categories.isNotEmpty()) { "sound_categories is empty: choose at least one of ${FieldReportableSoundCategory.entries.map(FieldSoundCategoryWireNames::name)}" }
        return orderedSoundCategories(categories)
    }
    val selection = enabledClassifierMembers ?: return DEFAULT_REPORTABLE_SOUND_CATEGORIES
    val chainJson = chainJsonWithExactlyTheseMembers(classifierChainJson ?: defaultFieldPhoneClassifierChainJson(), selection)
    val runningModelIds = parseFieldPhoneClassifierChain(chainJson).members.filter { it.enabled }.map { it.classifierModelId }.toSet()
    val covered = FieldReportableSoundCategory.entries.filter { category ->
        runningModelIds.containsAll(classifierModelIdsForSoundCategories(listOf(category)))
    }
    require(covered.isNotEmpty()) { "models ${selection.joinToString(",")} cover no sound category: add sound_categories or the models one needs" }
    return covered
}

/** [chainJson] with exactly the members [categories] need switched on (chain stages with their parent); thresholds kept. */
fun chainJsonForSoundCategories(chainJson: String, categories: List<FieldReportableSoundCategory>): String {
    val neededModelIds = classifierModelIdsForSoundCategories(categories).toSet()
    return parseFieldPhoneClassifierChain(chainJson).members.fold(chainJson) { editedChainJson, member ->
        setChainMemberEnabled(editedChainJson, member.memberId, member.classifierModelId in neededModelIds)
    }
}

private fun chainJsonWithExactlyTheseMembers(baseChainJson: String, selection: List<String>): String {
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
