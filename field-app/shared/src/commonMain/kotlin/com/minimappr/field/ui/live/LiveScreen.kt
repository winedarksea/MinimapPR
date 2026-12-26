package com.minimappr.field.ui.live

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalWindowInfo
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.min
import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.ui.FieldAppActions
import com.minimappr.field.ui.theme.FieldSpacing

/**
 * Running session or solo listening: header (role · transport, phones,
 * Stop), one status line and problem chips, the invite card while hosting,
 * the scene (height-capped so cards stay above the fold), then species
 * cards with "Other sounds" collapsed. Scrolls inside the caller's column.
 *
 * [inviteCard] is filled by the Start flow (Wi-Fi session name or cellular
 * join code); null hides the card. [sceneRenderer] is the seam a map
 * renderer replaces.
 */
@Composable
fun LiveScreen(
    serviceStatus: FieldServiceStatus,
    configuration: FieldLiveViewConfiguration,
    actions: FieldAppActions,
    inviteCard: LiveInviteCardState? = null,
    onRequestNewJoinCode: () -> Unit = {},
    /** Settings over Live (a joiner sees the host's values read-only); null hides the button. */
    onOpenSettings: (() -> Unit)? = null,
    screenConfiguration: LiveScreenConfiguration = LiveScreenConfiguration(),
    sceneRenderer: LiveSceneRenderer = remember(screenConfiguration) { CanvasLiveSceneRenderer(screenConfiguration) },
    entityPositionUncertainty: LiveEntityPositionUncertaintyReader = LiveEntityPositionUncertaintyReader.FROM_PICTURE,
    modifier: Modifier = Modifier,
    /** One optional permission next to the live view, or nothing (`FieldOptionalPermissionOffer`). */
    optionalPermissionOffer: @Composable () -> Unit = {},
) {
    val model = liveScreenModel(serviceStatus, configuration, screenConfiguration, entityPositionUncertainty)
    var highlightedSoundKey by remember { mutableStateOf<LiveSoundKey?>(null) }
    // A highlight for a species no longer listed would dim everything for nothing.
    val visibleHighlight = highlightedSoundKey?.takeIf { key -> (model.droneCards + model.gunshotExplosionCards + model.birdCards + model.otherSoundCards).any { it.soundKey == key } }
    Column(modifier = modifier.testTag(LiveScreenTestTags.SCREEN), verticalArrangement = Arrangement.spacedBy(FieldSpacing.medium)) {
        LiveHeader(model.header, actions.onStopService, onOpenSettings, screenConfiguration.headerStackedLayoutMinimumFontScale)
        LiveStatusAndProblems(model.statusLine, model.statusDetails, model.problemChips)
        optionalPermissionOffer()
        inviteCard?.let { state ->
            LiveInviteCard(state, onRequestNewJoinCode, countdownRefreshMilliseconds = screenConfiguration.inviteCountdownRefreshMilliseconds)
        }
        LiveSceneSection(model, visibleHighlight, sceneRenderer, configuration)
        LiveSpeciesList(LiveSpeciesListCards(model.droneCards, model.gunshotExplosionCards, model.birdCards, model.otherSoundCards), configuration, visibleHighlight) { key ->
            highlightedSoundKey = if (highlightedSoundKey == key) null else key
        }
    }
}

@Composable
private fun LiveSceneSection(model: LiveScreenModel, highlightedSoundKey: LiveSoundKey?, renderer: LiveSceneRenderer, configuration: FieldLiveViewConfiguration) {
    val windowHeight = with(LocalDensity.current) { LocalWindowInfo.current.containerSize.height.toDp() }
    BoxWithConstraints(Modifier.fillMaxWidth()) {
        val sceneHeight = min(maxWidth, windowHeight * configuration.plotMaximumHeightFractionOfWindow)
        renderer.Scene(model.scene, highlightedSoundKey, Modifier.fillMaxWidth().height(sceneHeight))
    }
    if (model.sceneHints.isNotEmpty()) {
        Text(
            model.sceneHints.joinToString(" "),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.testTag(LiveScreenTestTags.SCENE_HINTS),
        )
    }
}
