package com.minimappr.field.ui.live

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus

/** Everything the Live screen shows, derived purely from the service status. */
data class LiveScreenModel(
    val header: LiveHeaderModel,
    val statusLine: String,
    /** Clock health, layout freshness and the last call's result, as separate rows under [statusLine]. */
    val statusDetails: List<LiveStatusDetail>,
    val problemChips: List<LiveProblemChip>,
    val scene: LiveSceneModel,
    /** Plain-words notes under the scene about what its frame can and cannot say. */
    val sceneHints: List<String>,
    /** Drone-head drone detections, newest first; listed above the birds. */
    val droneCards: List<LiveSpeciesCard>,
    /** Birds plus unnamed labels (which might be birds), newest first. */
    val birdCards: List<LiveSpeciesCard>,
    /** Known non-bird classes, newest first; shown collapsed. */
    val otherSoundCards: List<LiveSpeciesCard>,
)

fun liveScreenModel(
    serviceStatus: FieldServiceStatus,
    liveViewConfiguration: FieldLiveViewConfiguration,
    screenConfiguration: LiveScreenConfiguration,
    entityPositionUncertainty: LiveEntityPositionUncertaintyReader,
    statusConfiguration: LiveStatusConfiguration = LiveStatusConfiguration(),
): LiveScreenModel {
    val session = serviceStatus.session
    val solo = serviceStatus.mode == FieldServiceMode.CAPTURE
    val picture = session?.picture
    val rows = picture?.speciesRows(serviceStatus.speciesNames, liveViewConfiguration, serviceStatus.regional).orEmpty()
    val scene = picture?.liveSceneModel(
        LiveSceneInputs(session.sync, serviceStatus.speciesNames, liveViewConfiguration, screenConfiguration, entityPositionUncertainty),
    ) ?: thisPhoneOnlyLiveScene(liveViewConfiguration, screenConfiguration)
    // Unlikely-here cards go below the rest, newest-first order kept within each part (stable sort), before the row caps.
    val cards = picture?.liveSpeciesCards(rows, scene, liveViewConfiguration).orEmpty().sortedBy { it.unlikelyHere }
    val cardsByCategory = cards.groupBy { it.category }
    val otherSoundCards = cardsByCategory[FieldSoundCategory.OTHER_SOUND].orEmpty()
    val droneCards = cardsByCategory[FieldSoundCategory.DRONE].orEmpty()
    val birdCards = cards.filter { it.category == FieldSoundCategory.BIRD || it.category == FieldSoundCategory.UNKNOWN }
    return LiveScreenModel(
        header = LiveHeaderModel(liveHeaderTitle(session, solo), liveHeaderPhones(picture, scene, solo)),
        statusLine = liveStatusLine(session, scene, solo, statusConfiguration),
        statusDetails = liveStatusDetails(session, solo, statusConfiguration),
        problemChips = liveProblemChips(session, serviceStatus.classifier, solo),
        scene = scene,
        sceneHints = liveSceneHints(scene),
        droneCards = droneCards.take(liveViewConfiguration.otherSoundsMaximumRowCount),
        birdCards = birdCards.take(liveViewConfiguration.speciesListMaximumRowCount),
        otherSoundCards = otherSoundCards.take(liveViewConfiguration.otherSoundsMaximumRowCount),
    )
}

internal fun liveSceneHints(scene: LiveSceneModel): List<String> = buildList {
    if (scene.frameKind == LiveSceneFrameKind.SOLVED_LAYOUT) add(LiveUserFacingText.LAYOUT_NOT_COMPASS_ALIGNED_HINT)
    if (scene.layoutMayBeMirrored) add(LAYOUT_MAY_BE_MIRRORED_HINT)
    if (scene.directions.any { it.rayAnglesRad.size > 1 }) add(LiveUserFacingText.MIRRORED_DIRECTION_HINT)
    if (scene.frameKind == LiveSceneFrameKind.SINGLE_PHONE) add(LiveUserFacingText.HEARD_NEARBY_HINT)
}
