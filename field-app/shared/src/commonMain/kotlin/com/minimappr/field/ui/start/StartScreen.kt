package com.minimappr.field.ui.start

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import com.minimappr.field.ui.components.FieldBanner
import com.minimappr.field.ui.components.FieldBannerAction
import com.minimappr.field.ui.components.FieldChoiceCard

/** What the Start screen can ask for. */
data class StartScreenCallbacks(
    val onOpenJoin: () -> Unit,
    val onOpenHost: () -> Unit,
    /** Solo is one tap: it starts listening straight away. */
    val onListenSolo: () -> Unit,
    val onOpenSettings: () -> Unit,
    val onBannerAction: (StartBannerAction) -> Unit,
)

/** Join / Host / Listen solo, Settings in the top bar, and at most one blocking banner. */
@Composable
fun StartScreen(banner: StartBanner?, callbacks: StartScreenCallbacks, modifier: Modifier = Modifier) {
    StartFlowScaffold(
        title = StartScreenCopy.TITLE,
        screenTestTag = StartFlowTestTags.START_SCREEN,
        modifier = modifier,
        trailingAction = StartFlowTopBarAction(StartScreenCopy.SETTINGS, callbacks.onOpenSettings, StartFlowTestTags.START_SETTINGS),
    ) {
        banner?.let { shown ->
            FieldBanner(
                message = shown.message,
                tone = shown.tone,
                action = shown.action?.let { action ->
                    FieldBannerAction(action.label, { callbacks.onBannerAction(action) }, StartFlowTestTags.START_BANNER_ACTION)
                },
                testTag = StartFlowTestTags.START_BANNER,
            )
        }
        FieldChoiceCard(
            title = StartScreenCopy.JOIN_TITLE,
            explanation = StartScreenCopy.JOIN_EXPLANATION,
            onClick = callbacks.onOpenJoin,
            testTag = StartFlowTestTags.START_JOIN,
        )
        FieldChoiceCard(
            title = StartScreenCopy.HOST_TITLE,
            explanation = StartScreenCopy.HOST_EXPLANATION,
            onClick = callbacks.onOpenHost,
            testTag = StartFlowTestTags.START_HOST,
        )
        FieldChoiceCard(
            title = StartScreenCopy.SOLO_TITLE,
            explanation = StartScreenCopy.SOLO_EXPLANATION,
            onClick = callbacks.onListenSolo,
            testTag = StartFlowTestTags.START_SOLO,
        )
    }
}
