package com.minimappr.field.ui.live

import androidx.compose.foundation.layout.heightIn
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.ui.theme.FieldSpacing

/**
 * Phones that lose the session if this one stops: those connected now to a
 * host. 0 for a joiner, solo listening, and a host whose phones have left
 * (the picture's members would still count them).
 */
internal fun FieldServiceStatus.phonesCutOffByStop(): Int =
    session?.takeIf { mode == FieldServiceMode.SESSION && it.isHost }?.transport?.connectedPeerCount ?: 0

@Composable
internal fun LiveStopQuestion(phoneCount: Int, onStop: () -> Unit, onKeepListening: () -> Unit) {
    AlertDialog(
        onDismissRequest = onKeepListening,
        modifier = Modifier.testTag(LiveScreenTestTags.STOP_QUESTION),
        title = { Text(LiveUserFacingText.STOP_QUESTION_TITLE) },
        text = { Text(LiveUserFacingText.stopQuestion(phoneCount)) },
        confirmButton = {
            Button(onClick = onStop, modifier = Modifier.heightIn(min = FieldSpacing.minimumTouchTarget).testTag(LiveScreenTestTags.STOP_CONFIRM)) {
                Text(LiveUserFacingText.STOP_FOR_EVERYONE)
            }
        },
        dismissButton = {
            TextButton(onClick = onKeepListening, modifier = Modifier.heightIn(min = FieldSpacing.minimumTouchTarget).testTag(LiveScreenTestTags.STOP_CANCEL)) {
                Text(LiveUserFacingText.KEEP_LISTENING)
            }
        },
    )
}
