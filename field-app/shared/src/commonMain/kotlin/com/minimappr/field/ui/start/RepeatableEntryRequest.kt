package com.minimappr.field.ui.start

import androidx.compose.runtime.saveable.Saver
import androidx.compose.runtime.saveable.listSaver
import com.minimappr.field.session.entry.HostingChoice
import com.minimappr.field.session.entry.JoinTarget
import com.minimappr.field.session.entry.SessionEntryRequest

private const val SOLO = "solo"
private const val HOST_WIFI = "host-wifi"
private const val HOST_CELLULAR = "host-cellular"
private const val JOIN_DISCOVERED = "join-discovered"
private const val JOIN_ADDRESS = "join-address"
private const val JOIN_CODE = "join-code"

/**
 * What Try again repeats, for saved state: the screen is built anew when the
 * phone is turned or its font size or theme changes. A join code is left
 * out, so that it stays only where it was typed ([JoinEntryDraft], dropped
 * once joined); [withCodeFrom] puts it back.
 */
internal val RepeatableEntryRequestSaver: Saver<SessionEntryRequest?, Any> = listSaver(
    save = { request ->
        when (request) {
            null -> emptyList()
            SessionEntryRequest.Solo -> listOf(SOLO)
            is SessionEntryRequest.Host -> listOf(if (request.choice == HostingChoice.Wifi) HOST_WIFI else HOST_CELLULAR)
            is SessionEntryRequest.Join -> when (val target = request.target) {
                is JoinTarget.Discovered -> listOf(JOIN_DISCOVERED, target.hostAddress, target.port, target.sessionIdHex)
                is JoinTarget.Address -> listOf(JOIN_ADDRESS, target.hostAndPort)
                is JoinTarget.Code -> listOf(JOIN_CODE)
            }
        }
    },
    restore = { saved ->
        when (saved.firstOrNull()) {
            SOLO -> SessionEntryRequest.Solo
            HOST_WIFI -> SessionEntryRequest.Host(HostingChoice.Wifi)
            HOST_CELLULAR -> SessionEntryRequest.Host(HostingChoice.Cellular)
            JOIN_DISCOVERED -> SessionEntryRequest.Join(JoinTarget.Discovered(saved[1] as String, saved[2] as Int, saved[3] as String?))
            JOIN_ADDRESS -> SessionEntryRequest.Join(JoinTarget.Address(saved[1] as String))
            JOIN_CODE -> SessionEntryRequest.Join(JoinTarget.Code(""))
            else -> null
        }
    },
)

/** The request with the code still typed on Join when saving left it out; null when that is gone too. */
internal fun SessionEntryRequest.withCodeFrom(draft: JoinEntryDraft, formatter: JoinCodeInputFormatter): SessionEntryRequest? {
    val target = (this as? SessionEntryRequest.Join)?.target as? JoinTarget.Code ?: return this
    if (target.typedJoinCode.isNotEmpty()) return this
    return if (formatter.isComplete(draft.typedCode)) SessionEntryRequest.Join(JoinTarget.Code(formatter.display(draft.typedCode))) else null
}
