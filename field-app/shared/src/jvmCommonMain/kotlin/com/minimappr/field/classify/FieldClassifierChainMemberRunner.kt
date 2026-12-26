package com.minimappr.field.classify

import com.minimappr.field.FieldClassifierConfiguration
import com.minimappr.field.ffi.embeddingHeadClipDecision
import com.minimappr.field.ffi.sessionLabelId

private const val NANOSECONDS_PER_MILLISECOND = 1_000_000.0

/** What one member did with one window. */
internal sealed interface FieldChainMemberWindowOutcome {
    data class Classified(val report: FieldWindowClassificationReport) : FieldChainMemberWindowOutcome

    /** Not run: the model is not available, or (chain stage) the parent produced nothing this window. */
    data class Skipped(val reasonWireName: String) : FieldChainMemberWindowOutcome

    data class PcmUnavailable(val failure: Throwable) : FieldChainMemberWindowOutcome

    data class Failed(val failure: Throwable) : FieldChainMemberWindowOutcome
}

/** One accepted window's working state, shared by its members in run order. */
internal class FieldChainWindowContext(
    val windowKey: FieldClassificationWindowKey,
    val offeredAtNanoTime: Long,
    private val pcmProvider: FieldClassificationWindowPcmProvider,
) {
    /** Embeddings by producing member id, for the chain stages that read them. */
    val embeddingsByMemberId = HashMap<String, FieldEmbeddingFrames>()

    fun pcmFor(classifierModelId: UShort): FloatArray = pcmProvider.pcmForClassifierModel(classifierModelId)
}

/**
 * Runs one ready member on one window: fetches the PCM its model takes,
 * runs inference and applies the member's gate. A BirdNET member first
 * applies the session's regional list ([birdnetRowAdmission], read per
 * window), so an unlikely, low-score species never takes a ranked place; it
 * goes through the same gate apart from the others. Session label ids come from
 * Rust (`session_label_id`) and the drone head's clip decision from Rust
 * (`embedding_head_clip_decision`), so phone and server share one rule.
 */
internal class FieldClassifierChainMemberRunner(
    private val configuration: FieldClassifierConfiguration,
    private val chainConfiguration: FieldClassifierChainConfiguration,
    private val monotonicNanoTime: () -> Long,
    private val birdnetRowAdmission: () -> FieldSpeciesRowAdmission,
) {
    fun run(member: FieldClassifierChainMemberPlan, stage: FieldClassifierChainStage, window: FieldChainWindowContext): FieldChainMemberWindowOutcome =
        when (stage) {
            is FieldClassifierChainStage.Species -> {
                val admission = if (member.classifierModelId == FieldClassifierModelIds.BIRDNET) birdnetRowAdmission() else FieldSpeciesRowAdmission.ALL
                runAudioMember(member, window) { samples -> stage.classifier.classifyWindow(samples, configuration.rankedSpeciesCount, admission) }
            }
            is FieldClassifierChainStage.SoundEvents -> runAudioMember(member, window) { samples ->
                val output = stage.classifier.classifyWindow(samples)
                window.embeddingsByMemberId[member.memberId] = output.embeddingFrames
                rankedSoundEvents(member, output, checkNotNull(stage.classifier.classMap) { "YAMNet class map not loaded" })
            }
            is FieldClassifierChainStage.EmbeddingHead -> runEmbeddingHead(member, stage.classifier, window)
        }

    private fun runAudioMember(
        member: FieldClassifierChainMemberPlan,
        window: FieldChainWindowContext,
        rankWindow: (FloatArray) -> FieldWindowSpeciesRanking,
    ): FieldChainMemberWindowOutcome {
        val samples = try {
            window.pcmFor(member.classifierModelId)
        } catch (providerFailure: Exception) {
            return FieldChainMemberWindowOutcome.PcmUnavailable(providerFailure)
        }
        return timedInference(member, window) {
            val ranking = rankWindow(samples)
            fun passingGate(ranked: List<ScoredSpecies>) = ranked.filter { it.score.toDouble() >= member.minConfidence }
            val reported = passingGate(ranking.admitted)
            MemberDetections(ranking.admitted, reported, passingGate(ranking.uncertain).takeIf { it.outscores(reported) }.orEmpty())
        }
    }

    /** A call shows one species. Like any runner-up, an uncertain one below the best other is not shown. */
    private fun List<ScoredSpecies>.outscores(others: List<ScoredSpecies>): Boolean {
        val best = firstOrNull()?.score ?: return false
        return others.all { it.score < best }
    }

    private fun rankedSoundEvents(member: FieldClassifierChainMemberPlan, output: FieldSoundEventWindowOutput, classMap: YamnetClassMap): FieldWindowSpeciesRanking {
        val scores = output.meanClassScores
        check(scores.size == classMap.size) { "YAMNet produced ${scores.size} classes, class map has ${classMap.size}" }
        val ranked = scores.indices.sortedByDescending { scores[it] }.take(chainConfiguration.rankedSoundEventCount).map { row ->
            val yamnetClass = classMap[row]
            ScoredSpecies(
                labelId = sessionLabelId(member.classifierModelId, row.toUInt()).toInt(),
                commonName = yamnetClass.displayName,
                scientificName = yamnetClass.audioSetMid,
                score = scores[row],
                classifierModelId = member.classifierModelId,
            )
        }
        return FieldWindowSpeciesRanking(ranked)
    }

    private fun runEmbeddingHead(
        member: FieldClassifierChainMemberPlan,
        classifier: FieldEmbeddingHeadClassifier,
        window: FieldChainWindowContext,
    ): FieldChainMemberWindowOutcome {
        val parentMemberId = checkNotNull(member.parentMemberId) { "embedding head ${member.memberId} has no parent member" }
        // The worker skips this stage before loading it when the parent produced nothing.
        val frames = checkNotNull(window.embeddingsByMemberId[parentMemberId]) { "no $parentMemberId embeddings this window" }
        return timedInference(member, window) {
            val labels = checkNotNull(classifier.labels) { "embedding head labels not loaded" }
            val probabilities = classifier.frameProbabilities(frames)
            val decision = embeddingHeadClipDecision(probabilities.toList(), labels.labels, labels.negativeLabel, member.embeddingHeadGates)
            fun scored(row: Int, score: Float) = ScoredSpecies(
                labelId = sessionLabelId(member.classifierModelId, row.toUInt()).toInt(),
                commonName = FieldSessionLabelNameLookup.droneHeadLabel(labels.labels[row]).commonName,
                scientificName = labels.labels[row],
                score = score,
                classifierModelId = member.classifierModelId,
            )
            val ranked = labels.labels.indices
                .filter { labels.labels[it] != labels.negativeLabel }
                .sortedByDescending { decision.clipMean[it] }
                .map { scored(it, decision.clipMean[it]) }
            // The Rust decision already applied every gate; "unknown" means nothing qualified.
            val reported = decision.winnerLabelIndex?.let { listOf(scored(it.toInt(), decision.confidence.toFloat())) } ?: emptyList()
            MemberDetections(ranked, reported)
        }
    }

    private fun timedInference(
        member: FieldClassifierChainMemberPlan,
        window: FieldChainWindowContext,
        infer: () -> MemberDetections,
    ): FieldChainMemberWindowOutcome {
        val inferenceStartNanoTime = monotonicNanoTime()
        val detections = try {
            infer()
        } catch (inferenceFailure: Exception) {
            return FieldChainMemberWindowOutcome.Failed(inferenceFailure)
        }
        val inferenceEndNanoTime = monotonicNanoTime()
        return FieldChainMemberWindowOutcome.Classified(
            FieldWindowClassificationReport(
                windowKey = window.windowKey,
                rankedSpecies = detections.ranked,
                reportedSpecies = detections.reported,
                uncertainSpecies = detections.uncertain,
                inferenceMilliseconds = (inferenceEndNanoTime - inferenceStartNanoTime) / NANOSECONDS_PER_MILLISECOND,
                queueWaitMilliseconds = (inferenceStartNanoTime - window.offeredAtNanoTime) / NANOSECONDS_PER_MILLISECOND,
                memberId = member.memberId,
                classifierModelId = member.classifierModelId,
            ),
        )
    }

    private class MemberDetections(val ranked: List<ScoredSpecies>, val reported: List<ScoredSpecies>, val uncertain: List<ScoredSpecies> = emptyList())

    companion object {
        const val PARENT_OUTPUT_UNAVAILABLE_REASON = "parent_output_unavailable"
    }
}
