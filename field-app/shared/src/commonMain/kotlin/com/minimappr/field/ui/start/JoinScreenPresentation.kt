package com.minimappr.field.ui.start

import com.minimappr.field.session.entry.DiscoveredSession
import com.minimappr.field.session.entry.SessionCompatibility

/** One Join list row, as drawn. */
data class JoinSessionRow(
    val stableId: String,
    val title: String,
    /** "3 phones" / "1 phone"; null when the host's advertisement does not say. */
    val phoneCountText: String?,
    val canJoin: Boolean,
    /** Shown greyed under the title when the row cannot be joined. */
    val blockedReason: String?,
    val session: DiscoveredSession,
)

const val NEEDS_APP_UPDATE_TEXT = "Needs app update"

/** Rows in the coordinator's order (it already puts joinable rows first and dedupes NSD renames). */
fun joinSessionRows(sessions: List<DiscoveredSession>): List<JoinSessionRow> = sessions.map { session ->
    val needsUpdate = session.compatibility == SessionCompatibility.HOST_RUNS_OTHER_APP_BUILD
    JoinSessionRow(
        stableId = session.stableId,
        title = session.hostDisplayName,
        phoneCountText = session.memberCount?.let(::phoneCountText),
        canJoin = session.canJoin,
        blockedReason = if (needsUpdate) NEEDS_APP_UPDATE_TEXT else null,
        session = session,
    )
}

fun phoneCountText(phoneCount: Int): String = if (phoneCount == 1) "1 phone" else "$phoneCount phones"

/** The Join screen's empty state: what the host has to do for a row to appear. */
object JoinEmptyStateText {
    const val TITLE = "No sessions on this Wi-Fi yet"
    const val MESSAGE =
        "Ask the host to tap Host a session → Over Wi-Fi on the same Wi-Fi or hotspot. " +
            "It appears here by the host's phone name. For a cellular session, enter the host's code below."
}

/**
 * As-you-type display for a relay join code: keeps letters and digits,
 * upper-cases them, caps the length and inserts the separator after the
 * lookup half ("k7qx731904" -> "K7QX-731904"). Display only: the FFI
 * parser decides validity when the join starts.
 */
class JoinCodeInputFormatter(private val configuration: StartFlowConfiguration = StartFlowConfiguration()) {
    fun compact(typed: String): String =
        typed.filter { it.isLetterOrDigit() }.uppercase().take(configuration.joinCodeCompactLength)

    fun display(typed: String): String {
        val compact = compact(typed)
        return if (compact.length <= configuration.joinCodeLookupLength) {
            compact
        } else {
            compact.substring(0, configuration.joinCodeLookupLength) + configuration.joinCodeSeparator +
                compact.substring(configuration.joinCodeLookupLength)
        }
    }

    /** Enough symbols typed to try a join. */
    fun isComplete(typed: String): Boolean = compact(typed).length == configuration.joinCodeCompactLength
}
