package com.minimappr.field.ui.start

import com.minimappr.field.session.entry.HostingBlocker
import com.minimappr.field.session.entry.HostingChoice
import com.minimappr.field.session.entry.HostingReadiness
import com.minimappr.field.session.entry.HostingReadinessByChoice
import com.minimappr.field.ui.theme.FieldStatusTone

/** One Host card, as drawn. */
data class HostChoiceCard(
    val choice: HostingChoice,
    val title: String,
    /** The plan's reasons for choosing this transport, one line each. */
    val reasons: List<String>,
    val readinessLabel: String,
    val readinessTone: FieldStatusTone,
    /** Why the card cannot start; null when ready. */
    val blockedExplanation: String?,
    val canStart: Boolean,
)

/** Card copy from the plan's Host design; wording is load-bearing (cellular is honest about earshot). */
object HostChoiceCopy {
    const val WIFI_TITLE = "Over Wi-Fi"
    val wifiReasons = listOf(
        "No mobile data, works with no cell signal.",
        "Everyone must be on the same Wi-Fi or hotspot.",
    )
    const val CELLULAR_TITLE = "Over cellular"
    val cellularReasons = listOf(
        "No shared Wi-Fi needed, works anywhere with signal.",
        "Uses a little mobile data.",
        "Phones still need to be within earshot of each other to locate birds.",
    )
    const val READY_LABEL = "Ready"
    const val BLOCKED_LABEL = "Not ready"
    const val CHECKING_LABEL = "Checking"
}

fun hostChoiceCards(readiness: HostingReadinessByChoice): List<HostChoiceCard> = HostingChoice.all.map { choice ->
    val cardReadiness = readiness.forChoice(choice)
    val (title, reasons) = when (choice) {
        HostingChoice.Wifi -> HostChoiceCopy.WIFI_TITLE to HostChoiceCopy.wifiReasons
        HostingChoice.Cellular -> HostChoiceCopy.CELLULAR_TITLE to HostChoiceCopy.cellularReasons
    }
    when (cardReadiness) {
        HostingReadiness.Ready -> HostChoiceCard(choice, title, reasons, HostChoiceCopy.READY_LABEL, FieldStatusTone.OK, null, canStart = true)
        is HostingReadiness.Blocked -> {
            // A relay check in flight is not a problem yet; say "Checking", not "Not ready".
            val stillChecking = cardReadiness.blockers.first() == HostingBlocker.RELAY_CHECK_IN_PROGRESS
            HostChoiceCard(
                choice = choice,
                title = title,
                reasons = reasons,
                readinessLabel = if (stillChecking) HostChoiceCopy.CHECKING_LABEL else HostChoiceCopy.BLOCKED_LABEL,
                readinessTone = if (stillChecking) FieldStatusTone.NEUTRAL else FieldStatusTone.WARNING,
                blockedExplanation = cardReadiness.primaryExplanation,
                canStart = false,
            )
        }
    }
}
