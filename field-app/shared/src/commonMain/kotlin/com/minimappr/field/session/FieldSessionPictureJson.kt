package com.minimappr.field.session

import com.minimappr.field.classify.FieldClassifierAvailability
import com.minimappr.field.ui.live.ENTITY_HORIZONTAL_POSITION_UNCERTAINTY_JSON_KEY
import com.minimappr.field.classify.FieldClassifierStatus
import com.minimappr.field.classify.FieldRegionalPicture
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.classify.putClassifierChainMembers
import com.minimappr.field.classify.wireName
import com.minimappr.field.ffi.FieldPictureCall
import com.minimappr.field.ffi.FieldPictureCoupleBearing
import com.minimappr.field.ffi.FieldPictureDetection
import com.minimappr.field.ffi.FieldPictureEntity
import com.minimappr.field.ffi.FieldPictureIsland
import com.minimappr.field.ffi.FieldPictureNode
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.ffi.FieldSpeciesScore
import com.minimappr.field.json.JsonObjectBuilder
import com.minimappr.field.json.jsonObject

/**
 * `SESSION_PICTURE {json}`: the contract `scripts/field_app/session_picture_parsing.py`
 * reads (docs/field_mode_progress/app_skeleton_C.md). snake_case keys; the
 * required ones are top-level `session_time_ns`, `self_node_id`, each
 * detection's `node_id` / `label_id` / `session_time_ns` (first sample of the
 * classified window) and each bearing's `node_a` / `node_b` /
 * `cone_angle_rad`. Hyperbola points are left out (plot-only, and long).
 * `calls` is one entry per host call (what the species list counts);
 * `recent_detections` stays one per window. A call joins its bearing on
 * `calls[].bearing_call_id` == `couple_bearings[].call_id`. The top-level
 * names `couple_bearings` / `recent_detections` predate the round-2
 * contract's `bearings` / `detections`; the parser accepts both.
 * [classifier] is this phone's worker status; null when it has none.
 * [session] adds this phone's Stage-1 / classification seam counters
 * (`seam`), which tell "nothing triggered" apart from "classified, nothing found".
 * [regional] adds each detection's and call's `regional_likelihood` /
 * `occurrence` and `classifier.regional` (this phone's view; UI-only).
 * FFI v8: calls and detections carry `bird_entity_id` (calls also
 * `bird_entity_ids`), the join key to `entities[]`; entities carry
 * `relative_horizontal_sigma_m` (1σ, no map anchor error) next to the
 * contour radius `horizontal_position_uncertainty_m` (≈ 2.465σ, anchor
 * error included); nodes carry clock health; `islands` carries layout
 * age, mirror (chirality) state and clock model age.
 */
fun FieldSessionPicture.toSessionPictureJson(
    classifier: FieldClassifierStatus?,
    names: FieldSpeciesNameLookup,
    session: FieldSessionStatus? = null,
    regional: FieldRegionalPicture = FieldRegionalPicture.INACTIVE,
): String = jsonObject {
    put("self_node_id", ownNodeId.toLong())
    put("session_time_ns", sessionTimeNs)
    put("host_node_id", hostNodeId?.toLong())
    put("event_log_head_sequence", eventLogHeadSequence.toLong())
    putObjects("nodes", nodes.map { node -> { pictureNode(node) } })
    putObjects("entities", entities.map { entity -> { pictureEntity(entity, names) } })
    putObjects("couple_bearings", coupleBearings.map { bearing -> { coupleBearing(bearing, names) } })
    putObjects("recent_detections", recentDetections.map { detection -> { detection(detection, names); regionalVerdict(detection.labelId, regional) } })
    putObjects("calls", calls.map { call -> { pictureCall(call, names); regionalVerdict(call.labelId, regional) } })
    putObjects("islands", islands.map { island -> { pictureIsland(island) } })
    if (classifier == null) put("classifier", null as String?) else putObject("classifier") { classifierBlock(classifier, regional) }
    session?.let { status -> putObject("seam") { seamBlock(status) } }
}

private fun JsonObjectBuilder.seamBlock(status: FieldSessionStatus) {
    put("stage1_triggers_opened", status.stage1TriggersOpened)
    put("stage1_onsets", status.stage1OnsetsDetected)
    put("windows_announced", status.classification.windowsAnnounced)
    put("windows_on_duty", status.classification.windowsOnDuty)
    put("detections_reported", status.classification.reportsSent)
    put("reports_rejected_not_in_session", status.classification.reportsRejectedNotInSession)
}

private fun JsonObjectBuilder.regionalVerdict(labelId: UInt?, regional: FieldRegionalPicture) {
    put("regional_likelihood", regional.likelihoodFor(labelId).wireName)
    put("occurrence", regional.occurrenceFor(labelId)?.asShortestDecimal())
}

/** A Float as the decimal it was written as (0.03), not its widened binary value (0.029999999329447746). */
private fun Float.asShortestDecimal(): Double = toString().toDouble()

private fun JsonObjectBuilder.speciesNames(labelId: UInt?, names: FieldSpeciesNameLookup) {
    val label = labelId?.let { names.labelFor(it.toInt()) }
    put("common_name", label?.commonName)
    put("scientific_name", label?.scientificName)
}

private fun JsonObjectBuilder.speciesScores(key: String, species: List<FieldSpeciesScore>) =
    putObjects(key, species.map { score -> { put("label_id", score.labelId.toLong()); put("score", score.score) } })

private fun JsonObjectBuilder.pictureNode(node: FieldPictureNode) {
    put("node_id", node.nodeId.toLong())
    put("is_self", node.isSelf)
    put("platform_name", node.platformName)
    put("can_classify", node.canClassify)
    put("island_id", node.islandId?.toLong())
    put("east_m", node.eastM)
    put("north_m", node.northM)
    put("up_m", node.upM)
    put("horizontal_sigma_m", node.horizontalSigmaM)
    put("display_name", node.displayName)
    put("clock_synced", node.clockSynced)
    put("is_clock_reference", node.isClockReference)
    put("clock_offset_sigma_s", node.clockOffsetSigmaS)
}

private fun JsonObjectBuilder.pictureIsland(island: FieldPictureIsland) {
    put("island_id", island.islandId.toLong())
    put("layout_epoch", island.layoutEpoch?.toLong())
    put("layout_age_s", island.layoutAgeS)
    put("chirality_locked", island.chiralityLocked)
    put("chirality_confidence", island.chiralityConfidence)
    put("mirror_resolved", island.mirrorResolved)
    put("clock_epoch", island.clockEpoch?.toLong())
    put("clock_reference_node_id", island.clockReferenceNodeId?.toLong())
    put("clock_model_age_s", island.clockModelAgeS)
}

private fun JsonObjectBuilder.pictureEntity(entity: FieldPictureEntity, names: FieldSpeciesNameLookup) {
    put("bird_entity_id", entity.birdEntityId.toLong())
    put("state", entity.state.name.lowercase())
    put("island_id", entity.islandId.toLong())
    put("east_m", entity.eastM)
    put("north_m", entity.northM)
    put("up_m", entity.upM)
    put(ENTITY_HORIZONTAL_POSITION_UNCERTAINTY_JSON_KEY, entity.horizontalPositionUncertaintyM)
    put("relative_horizontal_sigma_m", entity.relativeHorizontalSigmaM)
    put("bearing_from_node_id", entity.bearingFromNodeId?.toLong())
    put("bearing_azimuth_rad", entity.bearingAzimuthRad)
    put("bearing_sigma_rad", entity.bearingSigmaRad)
    put("label_id", entity.species.firstOrNull()?.labelId?.toLong())
    speciesNames(entity.species.firstOrNull()?.labelId, names)
    speciesScores("species", entity.species)
    put("last_heard_session_time_ns", entity.lastHeardSessionTimeNs)
}

private fun JsonObjectBuilder.coupleBearing(bearing: FieldPictureCoupleBearing, names: FieldSpeciesNameLookup) {
    put("call_id", bearing.callId.toLong())
    put("island_id", bearing.islandId.toLong())
    put("node_a", bearing.nodeA.toLong())
    put("node_b", bearing.nodeB.toLong())
    put("tdoa_s", bearing.tdoaS)
    put("tdoa_sigma_s", bearing.tdoaSigmaS)
    put("baseline_m", bearing.baselineM)
    put("baseline_sigma_m", bearing.baselineSigmaM)
    put("cone_angle_rad", bearing.coneAngleRad)
    put("cone_sigma_rad", bearing.coneSigmaRad)
    put("nearer_node", bearing.nearerNode?.toLong())
    put("label_id", bearing.labelId?.toLong())
    put("score", bearing.score)
    speciesNames(bearing.labelId, names)
    put("bird_entity_id", bearing.birdEntityId?.toLong())
    put("contributing_onset_frames", bearing.contributingOnsetFrames.toLong())
    put("session_time_ns", bearing.centreSessionTimeNs)
    put("call_onset_session_time_ns", bearing.callOnsetSessionTimeNs)
    put("first_detected_onset_offset_s", bearing.firstDetectedOnsetOffsetS)
    put("hyperbola_point_count", bearing.hyperbolaPoints.size)
}

private fun JsonObjectBuilder.detection(detection: FieldPictureDetection, names: FieldSpeciesNameLookup) {
    put("node_id", detection.nodeId.toLong())
    put("local_sequence", detection.localSequence.toLong())
    put("label_id", detection.labelId?.toLong())
    put("score", detection.score)
    speciesNames(detection.labelId, names)
    speciesScores("species", detection.species)
    put("session_time_ns", detection.sessionTimeNs)
    put("window_first_device_sample_index", detection.windowFirstDeviceSampleIndex.toLong())
    put("window_sample_count", detection.windowSampleCount.toLong())
    put("stage1_contrast_db", detection.stage1ContrastDb)
    put("call_id", detection.callId?.toLong())
    put("anchor_onset_session_time_ns", detection.anchorOnsetSessionTimeNs)
    put("bird_entity_id", detection.birdEntityId?.toLong())
}

private fun JsonObjectBuilder.pictureCall(call: FieldPictureCall, names: FieldSpeciesNameLookup) {
    put("call_id", call.callId.toLong())
    put("label_id", call.labelId?.toLong())
    speciesNames(call.labelId, names)
    put("best_score", call.bestScore)
    putLongs("node_ids", call.heardByNodeIds.map { it.toLong() })
    put("detection_count", call.detectionCount.toLong())
    put("onset_session_time_ns", call.onsetSessionTimeNs)
    put("localizable", call.localizable)
    put("regionally_unlikely", call.regionallyUnlikely)
    put("bearing_call_id", call.coupleBearingCallId?.toLong())
    put("bird_entity_id", call.birdEntityId?.toLong())
    putLongs("bird_entity_ids", call.birdEntityIds.map { it.toLong() })
}

private fun JsonObjectBuilder.classifierBlock(status: FieldClassifierStatus, regional: FieldRegionalPicture) {
    put("state", status.availability.wireName)
    put("model_loaded", status.availability is FieldClassifierAvailability.Ready)
    put("windows_accepted", status.acceptedWindowCount)
    put("windows_classified", status.classifiedWindowCount)
    put("windows_dropped", status.droppedBusyWindowCount)
    put("windows_skipped_unavailable", status.skippedUnavailableWindowCount)
    put("windows_failed", status.failedWindowCount)
    put("windows_pcm_unavailable", status.pcmUnavailableWindowCount)
    put("windows_report_failed", status.reportFailedWindowCount)
    put("window_in_flight", status.windowInFlight)
    put("latency_ms_last", status.lastInferenceMilliseconds)
    put("latency_ms_mean", status.meanInferenceMilliseconds)
    put("latency_ms_max", status.maximumInferenceMilliseconds)
    // Additive: per-member state and timing (bench per-model inference + thermal step).
    putClassifierChainMembers(status)
    putObject("regional") {
        put("state", regional.state.wireName)
        put("week", regional.week)
        put("occurrence_threshold", regional.occurrenceThreshold.asShortestDecimal())
    }
}
