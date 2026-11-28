package com.minimappr.field.ui.live

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import com.minimappr.field.ui.components.FieldCard
import com.minimappr.field.ui.theme.FieldStatusTone
import com.minimappr.field.ui.theme.FieldTheme
import kotlinx.coroutines.delay
import kotlin.time.Clock
import kotlin.time.ExperimentalTime

private const val MILLISECONDS_PER_SECOND = 1_000L
private const val SECONDS_PER_MINUTE = 60L
private const val TWO_DIGITS = 2

/** What the Live screen's invite card shows; the Start flow (U4) fills it from the session entry state. */
sealed interface LiveInviteCardState {
    /** Hosting over Wi-Fi: joiners find the session by this name under Join. */
    data class WifiSession(val advertisedSessionName: String) : LiveInviteCardState

    /** Hosting over cellular: the join code, its expiry and wrong attempts so far. */
    data class CellularJoinCode(
        val displayCode: String,
        val expiresAtUnixMs: Long,
        val failedAttempts: Int,
        val maximumFailedAttempts: Int,
    ) : LiveInviteCardState
}

/** "Expires in 4:07", or "Code expired" once past [expiresAtUnixMs]. */
fun joinCodeCountdownText(expiresAtUnixMs: Long, nowUnixMs: Long): String {
    val remainingSeconds = (expiresAtUnixMs - nowUnixMs) / MILLISECONDS_PER_SECOND
    if (remainingSeconds <= 0) return "Code expired"
    val seconds = (remainingSeconds % SECONDS_PER_MINUTE).toString().padStart(TWO_DIGITS, '0')
    return "Expires in ${remainingSeconds / SECONDS_PER_MINUTE}:$seconds"
}

/** "1 of 5 wrong attempts"; null before any. */
fun joinCodeFailedAttemptsText(failedAttempts: Int, maximumFailedAttempts: Int): String? =
    if (failedAttempts <= 0) null else "$failedAttempts of $maximumFailedAttempts wrong ${if (maximumFailedAttempts == 1) "attempt" else "attempts"}"

@OptIn(ExperimentalTime::class)
private fun systemUnixMs(): Long = Clock.System.now().toEpochMilliseconds()

/**
 * Invite card. Wi-Fi: the name others see under Join. Cellular: the code
 * large and monospaced, a live countdown, wrong attempts (warning colour)
 * and "New code" ([onRequestNewCode]).
 */
@Composable
fun LiveInviteCard(
    state: LiveInviteCardState,
    onRequestNewCode: () -> Unit,
    modifier: Modifier = Modifier,
    countdownRefreshMilliseconds: Long = LiveScreenConfiguration().inviteCountdownRefreshMilliseconds,
    currentTimeUnixMs: () -> Long = ::systemUnixMs,
) {
    FieldCard(modifier = modifier, testTag = LiveScreenTestTags.INVITE_CARD) {
        Text("Invite phones", style = MaterialTheme.typography.titleMedium)
        when (state) {
            is LiveInviteCardState.WifiSession -> Text(
                "Others on this Wi-Fi will see '${state.advertisedSessionName}' under Join.",
                style = MaterialTheme.typography.bodyMedium,
                modifier = Modifier.testTag(LiveScreenTestTags.INVITE_WIFI_TEXT),
            )
            is LiveInviteCardState.CellularJoinCode -> CellularJoinCodeBody(state, onRequestNewCode, countdownRefreshMilliseconds, currentTimeUnixMs)
        }
    }
}

@Composable
private fun CellularJoinCodeBody(
    state: LiveInviteCardState.CellularJoinCode,
    onRequestNewCode: () -> Unit,
    countdownRefreshMilliseconds: Long,
    currentTimeUnixMs: () -> Long,
) {
    var nowUnixMs by remember { mutableLongStateOf(currentTimeUnixMs()) }
    LaunchedEffect(state.expiresAtUnixMs) {
        while (true) {
            nowUnixMs = currentTimeUnixMs()
            if (nowUnixMs >= state.expiresAtUnixMs) break
            delay(countdownRefreshMilliseconds)
        }
    }
    Text("On the other phone: Join, then Enter a code.", style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
    Text(
        state.displayCode,
        style = MaterialTheme.typography.headlineMedium,
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.SemiBold,
        modifier = Modifier.testTag(LiveScreenTestTags.INVITE_CODE),
    )
    Row(modifier = Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.SpaceBetween) {
        Text(
            joinCodeCountdownText(state.expiresAtUnixMs, nowUnixMs),
            style = MaterialTheme.typography.bodyMedium,
            modifier = Modifier.weight(1f).testTag(LiveScreenTestTags.INVITE_COUNTDOWN),
        )
        OutlinedButton(onClick = onRequestNewCode, modifier = Modifier.testTag(LiveScreenTestTags.INVITE_NEW_CODE)) { Text("New code") }
    }
    joinCodeFailedAttemptsText(state.failedAttempts, state.maximumFailedAttempts)?.let { text ->
        Text(
            text,
            style = MaterialTheme.typography.bodyMedium,
            color = FieldTheme.statusPalette.colorsFor(FieldStatusTone.WARNING).content,
            modifier = Modifier.testTag(LiveScreenTestTags.INVITE_FAILED_ATTEMPTS),
        )
    }
}
