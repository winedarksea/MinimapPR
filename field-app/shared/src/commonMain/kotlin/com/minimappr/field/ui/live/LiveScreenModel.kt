package com.minimappr.field.ui.live

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus

/** Everything the Live screen shows, derived purely from the service status. */
data class LiveScreenModel(
    val header: LiveHeaderModel,
    val statusLine: String,
    val problemChips: List<LiveProblemChip>,
    val scene: LiveSceneModel,
    /** Plain-words notes under the scene about what its frame can and cannot say. */
    val sceneHints: List<String>,
    /** Birds plus unnamed labels (which might be birds), newest first. */
    val birdCards: List<LiveSpeciesCard>,
    /** Known non-bird classes, newest first; shown collapsed. */
    val otherSoundCards: List<LiveSpeciesCard>,
)

private const val MIRRORED_DIRECTION_HINT = "Each direction is drawn twice: two phones can't tell which side of their line a sound is on."
private const val LAYOUT_NOT_COMPASS_ALIGNED_HINT = "Phone layout from chirp ranging; not aligned to north."
private const val HEARD_NEARBY_HINT = "Sounds show as rings around the phone that heard them."

fun liveScreenModel(
    serviceStatus: FieldServiceStatus,
    liveViewConfiguration: FieldLiveViewConfiguration,
    screenConfiguration: LiveScreenConfiguration,
    entityPositionUncertainty: LiveEntityPositionUncertaintyReader,
): LiveScreenModel {
    val session = serviceStatus.session
    val solo = serviceStatus.mode == FieldServiceMode.CAPTURE
    val picture = session?.picture
    val rows = picture?.speciesRows(serviceStatus.speciesNames, liveViewConfiguration).orEmpty()
    val scene = picture?.liveSceneModel(
        LiveSceneInputs(session.sync, serviceStatus.speciesNames, liveViewConfiguration, screenConfiguration, entityPositionUncertainty, rows),
    ) ?: thisPhoneOnlyLiveScene(liveViewConfiguration, screenConfiguration)
    val cards = picture?.liveSpeciesCards(rows, scene).orEmpty()
    val (otherSoundCards, birdCards) = cards.partition { it.category == FieldSoundCategory.OTHER_SOUND }
    return LiveScreenModel(
        header = LiveHeaderModel(liveHeaderTitle(session, solo), liveHeaderPhones(picture, scene, solo)),
        statusLine = liveStatusLine(session, scene, solo),
        problemChips = liveProblemChips(session, serviceStatus.classifier, solo),
        scene = scene,
        sceneHints = liveSceneHints(scene),
        birdCards = birdCards.take(liveViewConfiguration.speciesListMaximumRowCount),
        otherSoundCards = otherSoundCards.take(liveViewConfiguration.otherSoundsMaximumRowCount),
    )
}

internal fun liveSceneHints(scene: LiveSceneModel): List<String> = buildList {
    if (scene.frameKind == LiveSceneFrameKind.SOLVED_LAYOUT) add(LAYOUT_NOT_COMPASS_ALIGNED_HINT)
    if (scene.directions.any { it.rayAnglesRad.size > 1 }) add(MIRRORED_DIRECTION_HINT)
    if (scene.frameKind == LiveSceneFrameKind.SINGLE_PHONE) add(HEARD_NEARBY_HINT)
}
