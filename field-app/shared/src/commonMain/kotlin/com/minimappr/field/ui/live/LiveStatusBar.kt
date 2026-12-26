package com.minimappr.field.ui.live

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalWindowInfo
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import com.minimappr.field.node.FieldCaptureServiceState
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.ui.theme.FieldSpacing

/** What the fixed bar says. [phonesText] is null while there is no session to count phones in. */
data class LiveStatusBarModel(val stateText: String, val phonesText: String?)

/**
 * Phones are counted from the transport's open connections. The session
 * picture never drops a member, so counting its nodes would keep counting a
 * phone that left. A joiner is connected to the host only and says so.
 */
fun liveStatusBarModel(serviceStatus: FieldServiceStatus): LiveStatusBarModel {
    val session = serviceStatus.session
    val solo = serviceStatus.mode == FieldServiceMode.CAPTURE
    val state = when {
        serviceStatus.serviceState == FieldCaptureServiceState.FAILED || session?.failure != null -> LiveUserFacingText.NOT_LISTENING
        !solo -> liveSessionTitle(session)
        serviceStatus.serviceState == FieldCaptureServiceState.STARTING -> LiveUserFacingText.STARTING_TITLE
        else -> LiveUserFacingText.LISTENING
    }
    val phones = if (solo) LiveUserFacingText.SOLO else session?.let { LiveUserFacingText.phonesConnected(it.transport.connectedPeerCount) }
    return LiveStatusBarModel(state, phones)
}

/** The bar's buttons besides Stop; a null action hides its button. */
internal data class LiveStatusBarActions(
    val onStop: () -> Unit,
    val onOpenSettings: (() -> Unit)?,
    val onToggleInvite: (() -> Unit)?,
    val inviteIsOpen: Boolean,
)

/**
 * Stays above the scrolling list. State, phone count and Stop share the first row, so
 * they are the part that shows even where large text on a short (landscape)
 * window makes the bar reach [maximumHeightFractionOfWindow] and scroll.
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun LiveStatusBar(bar: LiveStatusBarModel, actions: LiveStatusBarActions, maximumHeightFractionOfWindow: Float, modifier: Modifier = Modifier) {
    val windowHeight = with(LocalDensity.current) { LocalWindowInfo.current.containerSize.height.toDp() }
    Column(
        modifier = modifier
            .fillMaxWidth()
            .heightIn(max = windowHeight * maximumHeightFractionOfWindow)
            .verticalScroll(rememberScrollState())
            .testTag(LiveScreenTestTags.STATUS_BAR),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(FieldSpacing.small),
        ) {
            Column(Modifier.weight(1f)) {
                Text(
                    bar.stateText,
                    style = MaterialTheme.typography.titleLarge,
                    modifier = Modifier.semantics { heading() }.testTag(LiveScreenTestTags.HEADER_TITLE),
                )
                bar.phonesText?.let { Text(it, style = MaterialTheme.typography.bodyLarge, modifier = Modifier.testTag(LiveScreenTestTags.PHONE_COUNT)) }
            }
            Button(onClick = actions.onStop, modifier = Modifier.heightIn(min = FieldSpacing.minimumTouchTarget).testTag(LiveScreenTestTags.STOP)) {
                Text(LiveUserFacingText.STOP)
            }
        }
        FlowRow(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(FieldSpacing.small),
        ) {
            actions.onToggleInvite?.let { toggle ->
                BarTextButton(if (actions.inviteIsOpen) LiveUserFacingText.HIDE_INVITE else LiveUserFacingText.INVITE, toggle, LiveScreenTestTags.INVITE_TOGGLE)
            }
            actions.onOpenSettings?.let { BarTextButton(LiveUserFacingText.SETTINGS, it, LiveScreenTestTags.SETTINGS) }
        }
    }
}

@Composable
private fun BarTextButton(label: String, onClick: () -> Unit, testTag: String) {
    TextButton(onClick = onClick, modifier = Modifier.heightIn(min = FieldSpacing.minimumTouchTarget).testTag(testTag)) { Text(label) }
}
