package com.minimappr.field.ui.settings

import com.minimappr.field.models.FieldChainMemberModelState
import com.minimappr.field.models.FieldModelFileSource
import com.minimappr.field.models.FieldModelFileState
import com.minimappr.field.ui.NO_BREAK_SPACE
import com.minimappr.field.ui.WI_FI
import com.minimappr.field.ui.theme.FieldStatusTone
import kotlin.math.roundToLong

/** User-facing words for K1 model states, sources and sizes. */
object FieldModelStateLabels {
    private const val PERCENT = 100.0

    /** [member] null = the chain names a member this build has no manifest for. */
    fun stateLabel(member: FieldChainMemberModelState?): FieldModelStateLabel {
        if (member == null) return notAvailable()
        return when (val state = member.state) {
            is FieldModelFileState.Ready -> FieldModelStateLabel(FieldModelStateKind.READY, "Ready", FieldStatusTone.OK)
            FieldModelFileState.Verifying -> FieldModelStateLabel(FieldModelStateKind.VERIFYING, "Checking download…", FieldStatusTone.NEUTRAL)
            is FieldModelFileState.Failed -> FieldModelStateLabel(FieldModelStateKind.FAILED, "Failed: ${state.reason}", FieldStatusTone.PROBLEM)
            is FieldModelFileState.Downloading -> downloadingLabel(state)
            FieldModelFileState.Missing -> if (member.downloadAvailable) {
                val sizeSuffix = member.manifest.expectedTotalBytes?.let { " (${FieldByteSizeText.format(it)})" }.orEmpty()
                FieldModelStateLabel(FieldModelStateKind.DOWNLOAD_AVAILABLE, "Not downloaded$sizeSuffix", FieldStatusTone.WARNING)
            } else {
                notAvailable()
            }
        }
    }

    fun sourceText(member: FieldChainMemberModelState?): String? {
        val ready = member?.state as? FieldModelFileState.Ready ?: return null
        return when (ready.source) {
            FieldModelFileSource.BUNDLED_ASSET -> "Bundled with the app"
            FieldModelFileSource.DOWNLOADED -> "Downloaded"
            FieldModelFileSource.EXTERNALLY_PUSHED -> "Copied onto the phone"
        }
    }

    /** Expected download size when pinned, else what is on the phone; null when neither is known. */
    fun sizeText(member: FieldChainMemberModelState?): String? {
        if (member == null) return null
        val bytes = member.manifest.expectedTotalBytes ?: member.bytesUsedOnDevice.takeIf { it > 0 } ?: return null
        return FieldByteSizeText.format(bytes)
    }

    fun availableActions(member: FieldChainMemberModelState?): Set<FieldModelAction> {
        if (member == null) return emptySet()
        return when (member.state) {
            is FieldModelFileState.Downloading -> setOf(FieldModelAction.CANCEL_DOWNLOAD)
            FieldModelFileState.Verifying -> emptySet()
            FieldModelFileState.Missing, is FieldModelFileState.Failed -> buildSet {
                if (member.downloadAvailable) add(FieldModelAction.DOWNLOAD)
                if (member.canDelete) add(FieldModelAction.DELETE)
            }
            is FieldModelFileState.Ready -> if (member.canDelete) setOf(FieldModelAction.DELETE) else emptySet()
        }
    }

    private fun downloadingLabel(state: FieldModelFileState.Downloading): FieldModelStateLabel {
        state.waitingFor?.let { reason ->
            return FieldModelStateLabel(FieldModelStateKind.WAITING_FOR_NETWORK, reason.replaceFirstChar { it.uppercaseChar() }.replace("Wi-Fi", WI_FI), FieldStatusTone.WARNING)
        }
        val totalBytes = state.totalBytes
        val text = if (totalBytes != null && totalBytes > 0) {
            "Downloading ${(state.bytesSoFar * PERCENT / totalBytes).roundToLong().coerceIn(0, PERCENT.toLong())}%"
        } else {
            "Downloading ${FieldByteSizeText.format(state.bytesSoFar)}"
        }
        return FieldModelStateLabel(FieldModelStateKind.DOWNLOADING, text, FieldStatusTone.NEUTRAL)
    }

    private fun notAvailable() =
        FieldModelStateLabel(FieldModelStateKind.NOT_AVAILABLE_ON_THIS_PHONE, "Not available on this phone", FieldStatusTone.PROBLEM)
}

/** Decimal (SI) sizes with one decimal, the way download pages and Android's storage screen show them. */
object FieldByteSizeText {
    private const val BYTES_PER_KILOBYTE = 1_000.0
    private val UNITS = listOf("B", "kB", "MB", "GB")
    private const val TENTHS = 10.0

    fun format(bytes: Long): String {
        var value = bytes.toDouble()
        var unitIndex = 0
        while (value >= BYTES_PER_KILOBYTE && unitIndex < UNITS.lastIndex) {
            value /= BYTES_PER_KILOBYTE
            unitIndex++
        }
        if (unitIndex == 0) return "$bytes$NO_BREAK_SPACE${UNITS[0]}"
        val tenths = (value * TENTHS).roundToLong()
        return "${tenths / TENTHS.toLong()}.${tenths % TENTHS.toLong()}$NO_BREAK_SPACE${UNITS[unitIndex]}"
    }
}
