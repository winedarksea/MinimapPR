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
    /** What the card's button says when it starts the session. */
    val hostLabel: String,
    /** What it says instead while [blockedExplanation] is a missing or silent relay, which the user can set right here. */
    val relaySetupLabel: String? = null,
)

fun hostChoiceCards(readiness: HostingReadinessByChoice): List<HostChoiceCard> = HostingChoice.all.map { choice ->
    val cardReadiness = readiness.forChoice(choice)
    val (title, reasons, hostLabel) = when (choice) {
        HostingChoice.Wifi -> Triple(HostChoiceCopy.WIFI_TITLE, HostChoiceCopy.wifiReasons, HostChoiceCopy.WIFI_ACTION)
        HostingChoice.Cellular -> Triple(HostChoiceCopy.CELLULAR_TITLE, HostChoiceCopy.cellularReasons, HostChoiceCopy.CELLULAR_ACTION)
    }
    when (cardReadiness) {
        HostingReadiness.Ready -> HostChoiceCard(choice, title, reasons, HostChoiceCopy.READY_LABEL, FieldStatusTone.OK, null, canStart = true, hostLabel)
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
                hostLabel = hostLabel,
                relaySetupLabel = when (cardReadiness.blockers.first()) {
                    HostingBlocker.RELAY_NOT_CONFIGURED -> RelaySetupCopy.TITLE
                    HostingBlocker.RELAY_UNREACHABLE -> RelaySetupCopy.CHANGE_ADDRESS
                    else -> null
                },
            )
        }
    }
}
