package com.minimappr.field.ui.live

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.relocation.BringIntoViewRequester
import androidx.compose.foundation.relocation.bringIntoViewRequester
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import com.minimappr.field.ui.components.FieldButton
import com.minimappr.field.ui.components.FieldButtonRole
import com.minimappr.field.ui.components.FieldCard
import com.minimappr.field.ui.components.FieldWholeWordText
import com.minimappr.field.ui.theme.FieldStatusTone
import com.minimappr.field.ui.theme.FieldTheme
import kotlin.time.Clock
import kotlin.time.ExperimentalTime
import kotlinx.coroutines.delay

private const val MILLISECONDS_PER_SECOND = 1_000L
private const val SECONDS_PER_MINUTE = 60L
private const val TWO_DIGITS = 2

/** What the Live screen's invite card shows; the Start flow (U4) fills it from the session entry state. */
sealed interface LiveInviteCardState {
    /**
     * Hosting over Wi-Fi: joiners find the session by this name under Join.
     * [joinAddresses] ("ip:port", one per usable interface) are for a
     * network that blocks discovery: joiners type one under Join → Advanced.
     */
    data class WifiSession(val advertisedSessionName: String, val joinAddresses: List<String> = emptyList()) : LiveInviteCardState

    /** Hosting over cellular: the join code, its expiry and wrong attempts so far. */
    data class CellularJoinCode(
        val displayCode: String,
        val expiresAtUnixMs: Long,
        val failedAttempts: Int,
        val maximumFailedAttempts: Int,
    ) : LiveInviteCardState
}

/**
 * Whether the invitation shows before anyone asks for it. A join code never
 * does: whoever sees the screen could use it. The Wi-Fi one holds no secret
 * and is what a host needs first, so it stays until a phone is connected.
 */
internal fun LiveInviteCardState.opensByItself(connectedPeerCount: Int): Boolean = this is LiveInviteCardState.WifiSession && connectedPeerCount == 0

/** "Expires in 4:07", or "Code expired" once past [expiresAtUnixMs]. */
fun joinCodeCountdownText(expiresAtUnixMs: Long, nowUnixMs: Long): String {
    val remainingSeconds = (expiresAtUnixMs - nowUnixMs) / MILLISECONDS_PER_SECOND
    if (remainingSeconds <= 0) return LiveUserFacingText.CODE_EXPIRED
    val seconds = (remainingSeconds % SECONDS_PER_MINUTE).toString().padStart(TWO_DIGITS, '0')
    return LiveUserFacingText.codeExpiresIn(remainingSeconds / SECONDS_PER_MINUTE, seconds)
}

/** "1 of 5 wrong attempts"; null before any. */
fun joinCodeFailedAttemptsText(failedAttempts: Int, maximumFailedAttempts: Int): String? =
    if (failedAttempts <= 0) null else LiveUserFacingText.wrongAttempts(failedAttempts, maximumFailedAttempts)

@OptIn(ExperimentalTime::class)
private fun systemUnixMs(): Long = Clock.System.now().toEpochMilliseconds()

/**
 * Invite card. Wi-Fi: the name others see under Join. Cellular: the code
 * large and monospaced, a live countdown, wrong attempts (warning colour)
 * and "New code" ([onRequestNewCode]). [scrollIntoView]: whoever opened it
 * must see it, and above all what the other phone needs, in the little room
 * a sideways phone leaves.
 */
@Composable
fun LiveInviteCard(
    state: LiveInviteCardState,
    onRequestNewCode: () -> Unit,
    modifier: Modifier = Modifier,
    scrollIntoView: Boolean = false,
    countdownRefreshMilliseconds: Long = LiveScreenConfiguration().inviteCountdownRefreshMilliseconds,
    currentTimeUnixMs: () -> Long = ::systemUnixMs,
) {
    val card = remember { BringIntoViewRequester() }
    val whatTheOtherPhoneNeeds = remember { BringIntoViewRequester() }
    LaunchedEffect(scrollIntoView) {
        if (!scrollIntoView) return@LaunchedEffect
        // The card has no place in the list before its first frame.
        withFrameNanos { }
        card.bringIntoView()
        whatTheOtherPhoneNeeds.bringIntoView()
    }
    FieldCard(modifier = modifier.bringIntoViewRequester(card), testTag = LiveScreenTestTags.INVITE_CARD) {
        Text(LiveUserFacingText.INVITE_TITLE, style = MaterialTheme.typography.titleMedium)
        when (state) {
            is LiveInviteCardState.WifiSession -> WifiSessionBody(state, Modifier.bringIntoViewRequester(whatTheOtherPhoneNeeds))
            is LiveInviteCardState.CellularJoinCode -> CellularJoinCodeBody(state, Modifier.bringIntoViewRequester(whatTheOtherPhoneNeeds), onRequestNewCode, countdownRefreshMilliseconds, currentTimeUnixMs)
        }
    }
}

@Composable
private fun WifiSessionBody(state: LiveInviteCardState.WifiSession, sessionNameModifier: Modifier) {
    Text(
        LiveUserFacingText.wifiSessionVisibleUnderJoin(state.advertisedSessionName),
        style = MaterialTheme.typography.bodyMedium,
        modifier = sessionNameModifier.testTag(LiveScreenTestTags.INVITE_WIFI_TEXT),
    )
    if (state.joinAddresses.isEmpty()) return
    // Small and secondary: most joiners see the session by name; this is the fallback for NSD-blocking networks.
    Text(
        LiveUserFacingText.WIFI_JOIN_ADDRESSES_INTRO,
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
    // Whoever types an address must not take it for two.
    FieldWholeWordText(
        state.joinAddresses.joinToString("\n"),
        style = MaterialTheme.typography.bodyMedium.copy(fontFamily = FontFamily.Monospace),
        textModifier = Modifier.testTag(LiveScreenTestTags.INVITE_WIFI_ADDRESSES),
    )
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun CellularJoinCodeBody(
    state: LiveInviteCardState.CellularJoinCode,
    codeModifier: Modifier,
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
    Text(LiveUserFacingText.INVITE_CODE_INSTRUCTION, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
    FieldWholeWordText(
        state.displayCode,
        style = MaterialTheme.typography.headlineMedium.copy(fontFamily = FontFamily.Monospace, fontWeight = FontWeight.SemiBold),
        textModifier = codeModifier.testTag(LiveScreenTestTags.INVITE_CODE),
    )
    // With large text the button goes under the countdown, which would otherwise be broken inside its words.
    FlowRow(modifier = Modifier.fillMaxWidth(), itemVerticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.SpaceBetween) {
        Text(
            joinCodeCountdownText(state.expiresAtUnixMs, nowUnixMs),
            style = MaterialTheme.typography.bodyMedium,
            modifier = Modifier.testTag(LiveScreenTestTags.INVITE_COUNTDOWN),
        )
        FieldButton(LiveUserFacingText.NEW_CODE, FieldButtonRole.SECONDARY, onRequestNewCode, Modifier.testTag(LiveScreenTestTags.INVITE_NEW_CODE))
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
