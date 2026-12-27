package com.minimappr.field.ui.live

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.HorizontalDivider
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.ui.FieldAppActions
import com.minimappr.field.ui.theme.FieldSpacing

/**
 * Running session or solo listening. A fixed bar (state, connected phones,
 * Stop) over a scrolling column: the newest call, problems, the invitation
 * while open, where sounds were, recent calls by species, session details.
 * Fills the caller's space and scrolls by itself.
 *
 * [inviteCard] is filled by the Start flow (Wi-Fi session name or cellular
 * join code) and shown behind Invite; null means this phone does not host.
 * [sceneRenderer] is the seam a map renderer replaces.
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
    var selectedSoundKey by remember { mutableStateOf<LiveSoundKey?>(null) }
    // A highlight for a species no longer listed would dim everything for nothing.
    val visibleSelection = selectedSoundKey?.takeIf { key -> (model.droneCards + model.gunshotExplosionCards + model.birdCards + model.otherSoundCards).any { it.soundKey == key } }
    var inviteOpenedOrClosedByUser by rememberSaveable { mutableStateOf<Boolean?>(null) }
    val inviteIsOpen = inviteCard != null &&
        (inviteOpenedOrClosedByUser ?: inviteCard.opensByItself(connectedPeerCount = serviceStatus.session?.transport?.connectedPeerCount ?: 0))
    // Saveable: a rotation must neither answer the question nor lose it.
    var stopQuestionIsOpen by rememberSaveable { mutableStateOf(false) }
    // Not saveable: a rotation must not scroll back to an invitation opened long ago.
    var inviteWasTappedOpen by remember { mutableStateOf(false) }

    val phonesCutOffByStop = serviceStatus.phonesCutOffByStop()
    // Closed for good, not hidden: a phone coming back must not bring up a question asked before. Listening goes on.
    LaunchedEffect(phonesCutOffByStop == 0) { if (phonesCutOffByStop == 0) stopQuestionIsOpen = false }
    if (stopQuestionIsOpen && phonesCutOffByStop > 0) {
        LiveStopQuestion(
            phonesCutOffByStop,
            onStop = {
                stopQuestionIsOpen = false
                actions.onStopService()
            },
            onKeepListening = { stopQuestionIsOpen = false },
        )
    }
    Column(modifier = modifier.fillMaxSize().testTag(LiveScreenTestTags.SCREEN)) {
        LiveStatusBar(
            model.statusBar,
            LiveStatusBarActions(
                onStop = { if (phonesCutOffByStop > 0) stopQuestionIsOpen = true else actions.onStopService() },
                onOpenSettings = onOpenSettings,
                onToggleInvite = inviteCard?.let {
                    {
                        inviteOpenedOrClosedByUser = !inviteIsOpen
                        inviteWasTappedOpen = !inviteIsOpen
                    }
                },
                inviteIsOpen = inviteIsOpen,
            ),
            screenConfiguration.statusBarMaximumHeightFractionOfWindow,
        )
        HorizontalDivider()
        Column(
            modifier = Modifier.weight(1f).fillMaxWidth().verticalScroll(rememberScrollState()).padding(vertical = FieldSpacing.medium),
            verticalArrangement = Arrangement.spacedBy(FieldSpacing.medium),
        ) {
            LiveHeadlineCard(model.headlineCall, model.headlineWhere, model.headlineLastPlaced)
            LiveProblemChips(model.problemChips)
            if (inviteCard != null && inviteIsOpen) {
                LiveInviteCard(
                    inviteCard, onRequestNewJoinCode, scrollIntoView = inviteWasTappedOpen,
                    countdownRefreshMilliseconds = screenConfiguration.inviteCountdownRefreshMilliseconds,
                )
            }
            optionalPermissionOffer()
            LiveLocationSection(model, visibleSelection, sceneRenderer, configuration.plotMaximumHeightFractionOfWindow)
            LiveSpeciesList(LiveSpeciesListCards(model.droneCards, model.gunshotExplosionCards, model.birdCards, model.otherSoundCards), configuration, visibleSelection) { key ->
                selectedSoundKey = if (selectedSoundKey == key) null else key
            }
            LiveSessionDetails(model.statusDetails, model.phones)
        }
    }
}
