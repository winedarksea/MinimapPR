package com.minimappr.field.classify

import com.minimappr.field.ffi.FieldChainMember
import com.minimappr.field.ffi.FieldEmbeddingHeadGates
import com.minimappr.field.ffi.FieldSessionSettings
import com.minimappr.field.ffi.defaultFieldPhoneClassifierChainJson
import com.minimappr.field.ffi.parseFieldPhoneClassifierChain
import com.minimappr.field.models.FieldModelMemberIds

/**
 * One member the chain runtime runs on every accepted window. Gates are the
 * member's own (host chain or the host's published session settings), so a
 * threshold change applies on the next window without a model reload.
 */
data class FieldClassifierChainMemberPlan(
    /** Shared schema member id: `birdnet`, `yamnet`, `drone_head` (= model store member id). */
    val memberId: String,
    val classifierModelId: UShort,
    /** Report gate: a class at or above it is a detection (drone head: clip-mean gate). */
    val minConfidence: Double,
    val minFrameFraction: Double? = null,
    val ambientMargin: Double? = null,
    val minMeanConfidence: Double? = null,
    /** Chain stages only: the member whose embeddings this one reads (drone head → `yamnet`). */
    val parentMemberId: String? = null,
    /** Embedding heads: frames the winning class must win (null: the server default, 2, applied in Rust). */
    val minWinningFrameCount: UInt? = null,
) {
    val embeddingHeadGates: FieldEmbeddingHeadGates
        get() = FieldEmbeddingHeadGates(minConfidence, minFrameFraction, ambientMargin, minMeanConfidence, minWinningFrameCount)
}

/**
 * Which members run, in run order (each run member before its chain
 * stages). Built by the session/launch layer from one of two sources:
 * - [fromChainJson]: a chain document (host: its saved chain, or the FFI default);
 * - [fromSessionSettings]: `FieldMeshDevice.sessionSettings()` (joiner after
 *   adoption; also valid for a host, whose settings come from its chain),
 *   minus the models this phone reported missing.
 */
data class FieldClassifierChainPlan(val members: List<FieldClassifierChainMemberPlan>) {
    init {
        require(members.map { it.memberId }.toSet().size == members.size) { "duplicate chain member in plan: $members" }
    }

    /**
     * The members to run on one window, in run order: the plan minus the
     * models a clump partner covers under the host's rota
     * (`ClassificationWindowReady.offDutyClassifierModelIds`), and minus any
     * chain stage whose parent is skipped (it reads the parent's embeddings).
     * Filtered per window, never by replacing the plan, so the worker keeps
     * off-duty models loaded for the next window they are due.
     */
    fun membersOnDuty(offDutyClassifierModelIds: Set<UShort>): List<FieldClassifierChainMemberPlan> {
        if (offDutyClassifierModelIds.isEmpty()) return members
        val skippedMemberIds = members.filter { it.classifierModelId in offDutyClassifierModelIds }.map { it.memberId }.toSet()
        return members.filter { it.memberId !in skippedMemberIds && it.parentMemberId !in skippedMemberIds }
    }

    companion object {
        /** No members: windows are skipped (a joiner before adoption). */
        val EMPTY = FieldClassifierChainPlan(emptyList())

        /** BirdNET alone at [minConfidence]: the pre-chain behaviour. */
        fun birdnetOnly(minConfidence: Double): FieldClassifierChainPlan = FieldClassifierChainPlan(
            listOf(FieldClassifierChainMemberPlan(FieldModelMemberIds.BIRDNET, FieldClassifierModelIds.BIRDNET, minConfidence)),
        )

        /** The enabled members of a chain JSON (validated by Rust). Throws `FieldFfiException.InvalidArgument` on a bad document. */
        fun fromChainJson(chainJson: String): FieldClassifierChainPlan =
            FieldClassifierChainPlan(parseFieldPhoneClassifierChain(chainJson).members.filter { it.enabled }.map { it.toPlanMember() })

        /**
         * The session's members minus [FieldSessionSettings.locallyMissingClassifierModelIds].
         * The wire carries only model ids and gates; member ids and the
         * embedding parent come from [referenceChainJson] (the shared
         * registry's default chain), so no Kotlin table duplicates them.
         */
        fun fromSessionSettings(
            settings: FieldSessionSettings,
            referenceChainJson: String = defaultFieldPhoneClassifierChainJson(),
        ): FieldClassifierChainPlan {
            val referenceMembers = parseFieldPhoneClassifierChain(referenceChainJson).members.associateBy { it.classifierModelId }
            val missing = settings.locallyMissingClassifierModelIds.toSet()
            return FieldClassifierChainPlan(
                settings.classifierMembers.filter { it.classifierModelId !in missing }.map { sessionMember ->
                    val reference = requireNotNull(referenceMembers[sessionMember.classifierModelId]) {
                        "session classifier model ${sessionMember.classifierModelId} is not in the reference chain"
                    }
                    FieldClassifierChainMemberPlan(
                        memberId = reference.memberId,
                        classifierModelId = sessionMember.classifierModelId,
                        minConfidence = sessionMember.minConfidence.toDouble(),
                        minFrameFraction = sessionMember.minFrameFraction?.toDouble(),
                        ambientMargin = sessionMember.ambientMargin?.toDouble(),
                        minMeanConfidence = sessionMember.minMeanConfidence?.toDouble(),
                        parentMemberId = reference.parentMemberId.takeIf { reference.readsParentEmbeddings },
                        minWinningFrameCount = sessionMember.minWinningFrameCount,
                    )
                },
            )
        }
    }
}

private fun FieldChainMember.toPlanMember() = FieldClassifierChainMemberPlan(
    memberId = memberId,
    classifierModelId = classifierModelId,
    minConfidence = minConfidence,
    minFrameFraction = minFrameFraction,
    ambientMargin = ambientMargin,
    minMeanConfidence = minMeanConfidence,
    parentMemberId = parentMemberId.takeIf { readsParentEmbeddings },
    minWinningFrameCount = minWinningFrameCount,
)

/** Where the worker reads the plan, once per accepted window on the classifier thread. */
fun interface FieldClassifierChainPlanSource {
    fun currentPlan(): FieldClassifierChainPlan

    companion object {
        fun fixed(plan: FieldClassifierChainPlan) = FieldClassifierChainPlanSource { plan }
    }
}
