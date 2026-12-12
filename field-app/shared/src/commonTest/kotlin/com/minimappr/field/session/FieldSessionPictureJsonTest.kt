package com.minimappr.field.session

import com.minimappr.field.ui.live.LiveTestPictures.SECOND_NS
import com.minimappr.field.ui.live.LiveTestPictures.call
import com.minimappr.field.ui.live.LiveTestPictures.detection
import com.minimappr.field.ui.live.LiveTestPictures.entity
import com.minimappr.field.ui.live.LiveTestPictures.island
import com.minimappr.field.ui.live.LiveTestPictures.names
import com.minimappr.field.ui.live.LiveTestPictures.node
import com.minimappr.field.ui.live.LiveTestPictures.partnerId
import com.minimappr.field.ui.live.LiveTestPictures.picture
import com.minimappr.field.ui.live.LiveTestPictures.selfId
import kotlin.test.Test
import kotlin.test.assertTrue

/** FFI v8 picture fields reach the `SESSION_PICTURE` JSON under their snake_case keys. */
class FieldSessionPictureJsonTest {
    @Test
    fun v8IdentityGeometryAndClockFieldsAreDumped() {
        val json = picture(
            bearings = emptyList(),
            detections = listOf(detection(partnerId, 96 * SECOND_NS, 0.8f, birdEntityId = 7u)),
            calls = listOf(call(1u, 95 * SECOND_NS, 0.8f, listOf(selfId, partnerId), birdEntityIds = listOf(7u))),
            nodes = listOf(node(selfId, true, 0.0), node(partnerId, false, null)),
            entities = listOf(entity(7u, 3.0, 4.0, relativeSigmaM = 0.5, contourRadiusM = 4.2)),
            islands = listOf(island(layoutAgeS = 12.5, mirrorResolved = false)),
        ).toSessionPictureJson(classifier = null, names = names)
        listOf(
            "\"bird_entity_id\":7,\"bird_entity_ids\":[7]",
            "\"anchor_onset_session_time_ns\":96500000000,\"bird_entity_id\":7",
            "\"horizontal_position_uncertainty_m\":4.2,\"relative_horizontal_sigma_m\":0.5",
            "\"clock_synced\":true,\"is_clock_reference\":true,\"clock_offset_sigma_s\":2.0E-5",
            "\"clock_synced\":false,\"is_clock_reference\":false,\"clock_offset_sigma_s\":null",
            "\"islands\":[{\"island_id\":1,\"layout_epoch\":2,\"layout_age_s\":12.5",
            "\"chirality_locked\":false,\"chirality_confidence\":0.6,\"mirror_resolved\":false",
            "\"clock_epoch\":1,\"clock_reference_node_id\":10,\"clock_model_age_s\":5.0",
        ).forEach { key -> assertTrue(json.contains(key), "$key missing from $json") }
    }
}
