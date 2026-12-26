package com.minimappr.field.ui.live

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.classify.sessionSpeciesNames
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
    /** The newest named bird call, the same one the notification shows; null when none was heard. */
    val headlineCall: LiveHeadlineCall?,
    // The card lists below are complete; the screen cuts them to its row caps and offers the rest.
    /** Drone-category labels, newest first; listed above the birds. */
    val droneCards: List<LiveSpeciesCard>,
    /** Gunshot / explosion labels (experimental), newest first; listed above the birds. */
    val gunshotExplosionCards: List<LiveSpeciesCard>,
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
    // This phone's label files first, then the names the host logged (a joiner without the model).
    val names = serviceStatus.sessionSpeciesNames()
    val rows = picture?.speciesRows(names, liveViewConfiguration, serviceStatus.regional, captureTimesNs = session.callCaptureTimesNs).orEmpty()
    val scene = picture?.liveSceneModel(
        LiveSceneInputs(session.sync, names, liveViewConfiguration, screenConfiguration, entityPositionUncertainty, session.callCaptureTimesNs),
    ) ?: thisPhoneOnlyLiveScene(liveViewConfiguration, screenConfiguration)
    // An unlikely-here card keeps its place: moved down, the newest bird would fall past the row cap.
    val cards = picture?.liveSpeciesCards(rows, scene, liveViewConfiguration).orEmpty()
    val cardsByCategory = cards.groupBy { it.category }
    return LiveScreenModel(
        header = LiveHeaderModel(liveHeaderTitle(session, solo), liveHeaderPhones(picture, scene, solo)),
        statusLine = liveStatusLine(session, scene, solo, statusConfiguration),
        statusDetails = liveStatusDetails(session, solo, statusConfiguration),
        problemChips = liveProblemChips(session, serviceStatus.classifier, solo),
        scene = scene,
        sceneHints = liveSceneHints(scene),
        headlineCall = serviceStatus.headlineCall(liveViewConfiguration),
        droneCards = cardsByCategory[FieldSoundCategory.DRONE].orEmpty(),
        gunshotExplosionCards = cardsByCategory[FieldSoundCategory.GUNSHOT_EXPLOSION].orEmpty(),
        birdCards = cards.filter { it.category == FieldSoundCategory.BIRD || it.category == FieldSoundCategory.UNKNOWN },
        otherSoundCards = cardsByCategory[FieldSoundCategory.OTHER_SOUND].orEmpty(),
    )
}

internal fun liveSceneHints(scene: LiveSceneModel): List<String> = buildList {
    if (scene.frameKind == LiveSceneFrameKind.SOLVED_LAYOUT) add(LiveUserFacingText.LAYOUT_NOT_COMPASS_ALIGNED_HINT)
    if (scene.layoutMayBeMirrored) add(LAYOUT_MAY_BE_MIRRORED_HINT)
    if (scene.directions.any { it.rayAnglesRad.size > 1 }) add(LiveUserFacingText.MIRRORED_DIRECTION_HINT)
    if (scene.frameKind == LiveSceneFrameKind.SINGLE_PHONE) add(LiveUserFacingText.HEARD_NEARBY_HINT)
}
