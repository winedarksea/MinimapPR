package com.minimappr.field.ui.settings

import com.minimappr.field.ffi.FieldFfiException
import com.minimappr.field.ffi.parseFieldPhoneClassifierChain
import com.minimappr.field.ffi.setChainMemberEnabled
import com.minimappr.field.ffi.setChainMemberMinConfidence

/** [ClassifierChainEditor] over the shared Rust schema (the same parser the server-side fixture checks). */
object RustClassifierChainEditor : ClassifierChainEditor {
    override fun parseMembers(chainJson: String): ClassifierChainParseResult = try {
        ClassifierChainParseResult.Parsed(
            parseFieldPhoneClassifierChain(chainJson).members.map { member ->
                ClassifierChainMemberSummary(
                    memberId = member.memberId,
                    parentMemberId = member.parentMemberId,
                    switchedOn = member.switchedOn,
                    enabled = member.enabled,
                    minimumConfidence = member.minConfidence,
                    classifierModelId = member.classifierModelId,
                )
            },
        )
    } catch (failure: FieldFfiException) {
        ClassifierChainParseResult.Invalid(failure.message ?: failure.toString())
    }

    override fun setMemberEnabled(chainJson: String, memberId: String, enabled: Boolean): ClassifierChainEditResult =
        edit { setChainMemberEnabled(chainJson, memberId, enabled) }

    override fun setMemberMinimumConfidence(chainJson: String, memberId: String, minimumConfidence: Double): ClassifierChainEditResult =
        edit { setChainMemberMinConfidence(chainJson, memberId, minimumConfidence) }

    private inline fun edit(operation: () -> String): ClassifierChainEditResult = try {
        ClassifierChainEditResult.Edited(operation())
    } catch (failure: FieldFfiException) {
        ClassifierChainEditResult.Rejected(failure.message ?: failure.toString())
    }
}
