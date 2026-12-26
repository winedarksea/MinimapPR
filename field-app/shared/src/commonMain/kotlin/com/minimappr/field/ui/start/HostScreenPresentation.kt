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
    /** A relay address is missing or doesn't answer: offer to set it here. */
    val offersRelaySetup: Boolean = false,
)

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
                offersRelaySetup = cardReadiness.blockers.any { it == HostingBlocker.RELAY_NOT_CONFIGURED || it == HostingBlocker.RELAY_UNREACHABLE },
            )
        }
    }
}
