package com.minimappr.field.ui.start

import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.ffi.classifierModelIdsForSoundCategories
import com.minimappr.field.models.FieldChainMemberModelState
import com.minimappr.field.models.FieldModelFileState
import com.minimappr.field.settings.orderedSoundCategories
import com.minimappr.field.ui.settings.ClassifierChainParseResult

/** The Listen button's words, and whether a run started now would name anything. */
data class StartListenChoice(val title: String, val explanation: String, val namesSounds: Boolean)

/**
 * Names the chosen kinds of sound whose models are all on the phone: a run
 * looks for its models only when it starts, so a missing one is not
 * promised (the banner says what is missing).
 */
fun startListenChoice(
    chain: ClassifierChainParseResult,
    modelMembers: List<FieldChainMemberModelState>,
    chosenCategories: List<FieldReportableSoundCategory>,
): StartListenChoice {
    val readyMemberIds = modelMembers.filter { it.state is FieldModelFileState.Ready }.map { it.memberId }.toSet()
    val usableModelIds = (chain as? ClassifierChainParseResult.Parsed)?.members.orEmpty()
        .filter { it.enabled && it.memberId in readyMemberIds }
        .map { it.classifierModelId }
        .toSet()
    val nameable = orderedSoundCategories(chosenCategories).filter { usableModelIds.containsAll(classifierModelIdsForSoundCategories(listOf(it))) }
    if (nameable.isEmpty()) return StartListenChoice(StartScreenCopy.LISTEN_WITHOUT_NAMES_TITLE, StartScreenCopy.LISTEN_WITHOUT_NAMES_EXPLANATION, namesSounds = false)
    return StartListenChoice(StartScreenCopy.listenFor(nameable.map(StartScreenCopy::soundNoun)), StartScreenCopy.LISTEN_EXPLANATION, namesSounds = true)
}
