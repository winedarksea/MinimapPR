package com.minimappr.field.ui.heard

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.material3.Button
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import com.minimappr.field.heard.HeardCall
import com.minimappr.field.heard.HeardSession
import com.minimappr.field.ui.components.FieldEmptyState
import com.minimappr.field.ui.live.LiveUserFacingText
import com.minimappr.field.ui.theme.FieldSpacing
import com.minimappr.field.ui.theme.fieldScreenInsetsPadding

/** Every named call of the run that just ended, newest first. Done stays in reach under a list of any length. */
@Composable
fun HeardSessionScreen(session: HeardSession, clockText: FieldClockText, onDone: () -> Unit, modifier: Modifier = Modifier) {
    Surface(modifier = modifier.fillMaxSize().testTag(HeardSessionTestTags.SCREEN)) {
        Column(modifier = Modifier.fieldScreenInsetsPadding(), verticalArrangement = Arrangement.spacedBy(FieldSpacing.small)) {
            LazyColumn(modifier = Modifier.weight(1f).fillMaxWidth().testTag(HeardSessionTestTags.LIST)) {
                item { HeardSessionSummary(session, clockText) }
                itemsIndexed(session.calls) { index, call ->
                    HorizontalDivider()
                    HeardCallRow(call, clockText, Modifier.testTag(HeardSessionTestTags.call(index)))
                }
            }
            Button(onClick = onDone, modifier = Modifier.fillMaxWidth().heightIn(min = FieldSpacing.minimumTouchTarget).testTag(HeardSessionTestTags.DONE)) {
                Text(HeardSessionUserFacingText.DONE)
            }
        }
    }
}

@Composable
private fun HeardSessionSummary(session: HeardSession, clockText: FieldClockText) {
    Column(modifier = Modifier.padding(bottom = FieldSpacing.medium), verticalArrangement = Arrangement.spacedBy(FieldSpacing.extraSmall)) {
        Text(HeardSessionUserFacingText.TITLE, style = MaterialTheme.typography.headlineSmall, modifier = Modifier.semantics { heading() })
        Text(clockText.dateAndTimeRange(session.startedAtUnixMs, session.endedAtUnixMs), style = MaterialTheme.typography.bodyLarge)
        if (session.calls.isEmpty()) {
            FieldEmptyState(HeardSessionUserFacingText.NOTHING_HEARD_TITLE, HeardSessionUserFacingText.NOTHING_HEARD_MESSAGE, testTag = HeardSessionTestTags.EMPTY)
            return@Column
        }
        Text(HeardSessionUserFacingText.callCount(session), style = MaterialTheme.typography.bodyLarge, modifier = Modifier.testTag(HeardSessionTestTags.SUMMARY))
        Text(HeardSessionUserFacingText.TEXT_ONLY, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

@Composable
private fun HeardCallRow(call: HeardCall, clockText: FieldClockText, modifier: Modifier = Modifier) {
    val lines = listOfNotNull(
        call.capturedAtUnixMs?.let(clockText::timeOfDay) ?: HeardSessionUserFacingText.TIME_UNKNOWN,
        call.whereText,
        if (call.unusualHere) LiveUserFacingText.UNUSUAL_HERE else null,
    )
    val spoken = (listOf(call.commonName) + lines).joinToString()
    Column(modifier = modifier.fillMaxWidth().semantics(mergeDescendants = true) { contentDescription = spoken }.padding(vertical = FieldSpacing.small)) {
        Text(call.commonName, style = MaterialTheme.typography.titleMedium)
        lines.forEach { Text(it, style = MaterialTheme.typography.bodyMedium) }
    }
}
